//! **Presolve**: a reversible model-reduction stage that runs *before* the
//! [`simplex`](crate::lp::simplex) driver sees the [`Model`].
//!
//! Presolve shrinks and tightens the model — remove empty/redundant rows, fix
//! variables, fold singleton rows into column bounds, tighten bounds by
//! constraint propagation, substitute variables out through equality rows
//! (doubleton and longer aggregator / free-column rows, fill-guarded), and
//! drop dominated constraints — so every downstream solve works a smaller,
//! better conditioned problem (presolve applies transformations before the search to shrink and tighten the model, and is often the single biggest
//! win available),
//! It is **off the
//! simplex hot path**: it runs once, transforms the model, and the driver is
//! unchanged.
//!
//! ## Reversibility (the contract)
//!
//! Every reduction that removes a variable is recorded in an ordered
//! [`Reductions`] log. After the reduced model is solved, [`Reductions::postsolve`]
//! replays the log **in reverse** to map the reduced primal point back to the
//! *original* variable space exactly — same `n`, same column order
//! (a presolve must be reversible: every reduction has to be undone to recover a solution to the
//! original model). Reductions that
//! only *tighten* a bound (constraint propagation) keep the variable in place and
//! so need no postsolve entry — the tighter box is still a valid box for the
//! original variable.
//!
//! ## Pluggable seam (ADR 0002 (Pluggable strategies))
//!
//! Which reductions run is a [`Presolver`] strategy, statically dispatched so it
//! costs nothing when unused. [`IdentityPresolve`] is the no-op oracle (returns
//! the model untouched, an empty log); [`DefaultPresolve`] is the baseline
//! reduction set. Callers that want presolve do
//! `let (reduced, log) = presolver.presolve(&lp); … solve(&reduced) …;
//! let x = log.postsolve(&sol.x);`.

use std::cell::{Cell, RefCell};

use crate::lp::compensated::Compensated;
use crate::model::{Model, Sense, VarType};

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
    Fixed { orig_col: usize, value: f64 },
    /// Two parallel columns were merged (duplicate-column rule): the kept column
    /// `kept_orig_col` now represents `z = x_kept + scale·x_twin` with Minkowski-summed
    /// bounds, and the twin `orig_col` was removed. The recorded bounds are each column's
    /// bounds **at merge time** (later merges into the same kept column fold on top, and
    /// reverse replay unwinds them one at a time). Postsolve splits the solved `z` into
    /// `x_kept ∈ [kept_lo, kept_hi]` and `x_twin ∈ [twin_lo, twin_hi]` — always possible
    /// because `z`'s bounds are exactly the sum of the two intervals.
    Merged {
        orig_col: usize,
        kept_orig_col: usize,
        scale: f64,
        kept_lo: f64,
        kept_hi: f64,
        twin_lo: f64,
        twin_hi: f64,
        /// Whether the kept (as it stood at merge time) and the twin must take integral values:
        /// the MIP mode's integer merges. Postsolve then splits `z` into integral parts.
        kept_int: bool,
        twin_int: bool,
    },
    /// A variable was eliminated via an equality row. The column `orig_col` was
    /// removed by substituting
    ///   `x[orig_col] = intercept - Σ_k sub_coeff_k · x[dep_orig_col_k]`
    /// derived from an equality `a·x_p + Σ_k b_k·x_k = rhs` with
    /// `intercept = rhs/a`, `sub_coeff_k = b_k/a`. A **doubleton** is the
    /// single-dep special case (`deps.len() == 1`); the general
    /// **aggregator / free-column** substitution carries one entry per other
    /// nonzero of the equality row. Postsolve replays in reverse, so every
    /// `dep_orig_col_k` is already filled when this step is replayed.
    Substituted {
        orig_col: usize,
        intercept: f64,
        /// `(dep_orig_col, sub_coeff)` per surviving term of the equality row.
        deps: Vec<(usize, f64)>,
    },
    /// **A zero-cost singleton column absorbed into its row's bounds.**
    ///
    /// A column that appears in exactly one row and carries **no objective coefficient** is a
    /// slack: only that row constrains it, and nothing rewards moving it. Its whole contribution to
    /// the row is the interval `a·[lo, hi]`, so the row can carry that interval in its own bounds
    /// and the column can leave:
    ///
    /// ```text
    ///   row_lo ≤ Σ_{k≠j} a_k x_k + a·x_j ≤ row_hi ,  lo ≤ x_j ≤ hi
    ///     ⟺   row_lo − max(a·x_j) ≤ Σ_{k≠j} a_k x_k ≤ row_hi − min(a·x_j)
    /// ```
    ///
    /// This is the **column-side dual of the singleton-row fold** we already ship (`(a)` in the
    /// pass loop, which folds a singleton *row* into a *column's* bounds). It removes a column and
    /// **keeps the row** — what separates the reductions on a model whose singleton columns are
    /// almost all zero-cost.
    ///
    /// Exactness: every original-feasible point drops to a reduced-feasible one (the widened bounds
    /// are the projection), and every reduced-feasible point extends back by the postsolve below —
    /// at the *same* objective, because `c_j = 0`. So the optima coincide.
    ///
    /// `deps` carries the row's other live terms at absorption time so postsolve can rebuild the
    /// remaining activity, exactly as [`Reduction::Substituted`] does.
    SlackAbsorbed {
        orig_col: usize,
        /// The column's coefficient in its one row.
        coeff: f64,
        /// The column's box at absorption time.
        col_lo: f64,
        col_hi: f64,
        /// The row's bounds **before** widening.
        row_lo: f64,
        row_hi: f64,
        /// `(dep_orig_col, coeff)` for every other live term of that row.
        deps: Vec<(usize, f64)>,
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
    /// Whether the presolve ran in its MIP mode ([`DefaultPresolve::mip_mode`]), so the points
    /// postsolved through this log come from a search rather than from an LP solve. A search
    /// accepts a point that breaks a row by its feasibility tolerance, and a later reduction can
    /// enlarge that distance, so no tolerance [`Self::postsolve`] could hold such a point to is
    /// right: it recovers the nearest point of each removed column's box, and the search
    /// verifies the result on the original model and rejects it there if it fails.
    mip_mode: bool,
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
            mip_mode: false,
        }
    }

    /// Number of variables in the **original** model.
    #[must_use]
    pub fn orig_num_cols(&self) -> usize {
        self.orig_num_cols
    }

    /// For each original column, the reduced-model column whose value postsolve gives it
    /// unchanged: `Some(j)` when the column survived as reduced column `j` and no twin was
    /// merged into it, `None` when presolve removed it or merged a twin into it (its reduced
    /// column then holds the pair's sum). A statement about the original column — a bound, or a
    /// relation between columns that holds at every point postsolve returns — holds for the
    /// reduced column it maps to.
    #[must_use]
    pub fn reduced_columns(&self) -> Vec<Option<usize>> {
        let mut map = vec![None; self.orig_num_cols];
        for (reduced_j, &orig_j) in self.kept_cols.iter().enumerate() {
            map[orig_j] = Some(reduced_j);
        }
        for step in &self.steps {
            if let &Reduction::Merged { kept_orig_col, .. } = step {
                map[kept_orig_col] = None;
            }
        }
        map
    }

    /// Number of columns that were **fixed and removed** — contributes to
    /// [`PresolveStats::fixed_columns`].
    #[must_use]
    pub fn fixed_columns(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Reduction::Fixed { .. }))
            .count()
    }

    /// Number of columns **substituted out via an equality row** — what the multi-substitution
    /// status-preservation test reads to assert the substitutions the drain loop is meant to drain
    /// actually fired.
    // Number of columns **substituted out via an equality row** — the multi-substitution
    // lever's public observable (its status-preservation test asserts the substitutions the
    // drain loop is meant to drain actually fired).
    #[must_use]
    pub fn substituted_columns(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Reduction::Substituted { .. }))
            .count()
    }

    /// Number of columns removed by the **duplicate-column merge**
    /// (`stats.presolve.merged_columns`); a run that claims the rule fired must move this count.
    // Number of columns removed by the **duplicate-column merge** — the lever's public
    // observable (`stats.presolve.merged_columns`); an arm that claims the rule fired must
    // move this count.
    #[must_use]
    pub fn merged_columns(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Reduction::Merged { .. }))
            .count()
    }

    /// Number of **zero-cost singleton columns absorbed into their row's bounds**
    /// (`stats.presolve.absorbed_columns`). A run claiming the rule fired must move this count.
    // Number of **zero-cost singleton columns absorbed into their row's bounds** — the
    // lever's non-vacuity observable (`stats.presolve.absorbed_columns`). An arm claiming the rule
    // fired must move this count.
    #[must_use]
    pub fn absorbed_columns(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Reduction::SlackAbsorbed { .. }))
            .count()
    }

    /// Map a reduced-model primal point back to the original variable space.
    ///
    /// `reduced_x` must have one entry per surviving column (the reduced model's
    /// `n`, i.e. [`Self`]'s `kept_cols` length). Returns a vector of length
    /// [`Self::orig_num_cols`]: surviving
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
        // The checks below that hold a recovered value to its box assume a reduced point that an
        // LP solve returned, feasible to the simplex's own tolerance. A search's point is not
        // held to them (see `Self::mip_mode`).
        let lp_point = !self.mip_mode;

        // Surviving columns take their solved values.
        for (reduced_j, &orig_j) in self.kept_cols.iter().enumerate() {
            x[orig_j] = reduced_x[reduced_j];
        }

        // Removed columns take their pinned/computed values. Replaying in reverse
        // ensures that when a Substituted step is replayed, its dep_orig_col
        // is already filled (it either survived or was removed *later* in forward
        // order, hence *earlier* in this reversed pass).
        for step in self.steps.iter().rev() {
            match step {
                &Reduction::Fixed { orig_col, value } => {
                    x[orig_col] = value;
                }
                &Reduction::Merged {
                    orig_col,
                    kept_orig_col,
                    scale,
                    kept_lo,
                    kept_hi,
                    twin_lo,
                    twin_hi,
                    kept_int,
                    twin_int,
                } => {
                    // Split z = x_kept + scale·x_twin back into its pair. z sits within the
                    // Minkowski-summed bounds, so the feasible x_twin interval
                    //   { t ∈ [twin_lo, twin_hi] : z − scale·t ∈ [kept_lo, kept_hi] }
                    // is non-empty; pick its point closest to twin_lo (any point is optimal —
                    // the pair's objective is constant along the split by construction).
                    let z = x[kept_orig_col];
                    debug_assert!(
                        z.is_finite(),
                        "postsolve: kept column {kept_orig_col} not filled when splitting {orig_col}",
                    );
                    // x_kept ∈ [kept_lo, kept_hi] ⟺ scale·t ∈ [z − kept_hi, z − kept_lo].
                    let (feas_lo, feas_hi) = if scale > 0.0 {
                        ((z - kept_hi) / scale, (z - kept_lo) / scale)
                    } else {
                        ((z - kept_lo) / scale, (z - kept_hi) / scale)
                    };
                    // Both interval ends can be ±inf (unbounded pieces); the clamps below only
                    // ever compare, so no inf arithmetic is performed on them. Seed from 0 so a
                    // fully unbounded intersection (both columns free) yields a finite split
                    // instead of clamping to an infinite end.
                    let (t_lo, t_hi) = (twin_lo.max(feas_lo), twin_hi.min(feas_hi));
                    let t = if twin_int {
                        integral_point(t_lo, t_hi)
                    } else if kept_int {
                        // The kept part z − scale·t must be the integer: pick it, then solve for t.
                        let (x_lo, x_hi) = if scale > 0.0 {
                            (z - scale * t_hi, z - scale * t_lo)
                        } else {
                            (z - scale * t_lo, z - scale * t_hi)
                        };
                        (z - integral_point(x_lo, x_hi)) / scale
                    } else {
                        0.0_f64.max(t_lo).min(t_hi)
                    };
                    // Guard the seam against round-off at the interval ends: t must be a real
                    // point of both intervals (an empty intersection would mean the folded
                    // bounds were not the Minkowski sum — a construction bug, not data). An
                    // integral split may move t by the relaxation `integral_point` allows.
                    let seam = if kept_int || twin_int {
                        1e-7 + MERGE_SPLIT_INT_TOL / scale.abs().min(1.0)
                    } else {
                        1e-7
                    };
                    debug_assert!(
                        !lp_point || (t >= twin_lo - seam && t <= twin_hi + seam),
                        "postsolve: twin split {t} outside [{twin_lo}, {twin_hi}]",
                    );
                    x[orig_col] = t;
                    x[kept_orig_col] = z - scale * t;
                    debug_assert!(
                        !lp_point
                            || (x[kept_orig_col] >= kept_lo - 1e-6 * (1.0 + kept_hi.abs())
                                && x[kept_orig_col] <= kept_hi + 1e-6 * (1.0 + kept_hi.abs())),
                        "postsolve: kept split {} outside [{kept_lo}, {kept_hi}]",
                        x[kept_orig_col],
                    );
                }
                Reduction::Substituted {
                    orig_col,
                    intercept,
                    deps,
                } => {
                    let (orig_col, intercept) = (*orig_col, *intercept);
                    // x[orig_col] = intercept - Σ_k sub_coeff_k * x[dep_k].
                    let mut value = intercept;
                    for &(dep_orig_col, sub_coeff) in deps {
                        debug_assert!(
                            x[dep_orig_col].is_finite(),
                            "postsolve: dep column {dep_orig_col} not filled when recovering {orig_col}",
                        );
                        value -= sub_coeff * x[dep_orig_col];
                    }
                    x[orig_col] = value;
                }
                Reduction::SlackAbsorbed {
                    orig_col,
                    coeff,
                    col_lo,
                    col_hi,
                    row_lo,
                    row_hi,
                    deps,
                } => {
                    // Rebuild the row's remaining activity, then put the absorbed column
                    // back anywhere that satisfies BOTH its own box and the row's original bounds.
                    // Such a point exists by construction: the reduced row carried
                    // `[row_lo − max(a·x_j), row_hi − min(a·x_j)]`, so a reduced-feasible activity
                    // leaves a non-empty slot for `a·x_j`.
                    let (orig_col, a) = (*orig_col, *coeff);
                    let mut rest = 0.0_f64;
                    for &(dep_orig_col, c) in deps {
                        debug_assert!(
                            x[dep_orig_col].is_finite(),
                            "postsolve: dep column {dep_orig_col} not filled when recovering {orig_col}",
                        );
                        rest += c * x[dep_orig_col];
                    }
                    // The term `a·x_j` must land in the row's residual slot AND in `a·[lo, hi]`.
                    let (t_lo, t_hi) = if a > 0.0 {
                        (a * *col_lo, a * *col_hi)
                    } else {
                        (a * *col_hi, a * *col_lo)
                    };
                    // Infinite ends stay infinite; only comparisons are performed on them.
                    let slot_lo = if row_lo.is_finite() {
                        *row_lo - rest
                    } else {
                        f64::NEG_INFINITY
                    };
                    let slot_hi = if row_hi.is_finite() {
                        *row_hi - rest
                    } else {
                        f64::INFINITY
                    };
                    // Seed from 0 so a fully unbounded slot yields a finite value rather than an
                    // infinite end (mirrors the `Merged` split above).
                    let t = 0.0_f64.max(t_lo).max(slot_lo).min(t_hi).min(slot_hi);
                    // A reduced point that misses the row leaves a slot outside `a·[lo, hi]` by
                    // the same distance; the clamp below then seats the column on its nearer
                    // bound, and the row keeps that violation for the caller to judge.
                    debug_assert!(
                        !lp_point
                            || (t >= t_lo - 1e-7 * (1.0 + t_lo.abs())
                                && t <= t_hi + 1e-7 * (1.0 + t_hi.abs())),
                        "postsolve: absorbed term {t} outside a·[lo,hi] = [{t_lo}, {t_hi}] \
                         for column {orig_col}",
                    );
                    // Back out x_j, then clamp into its own box against round-off in the divide.
                    x[orig_col] = (t / a).clamp(*col_lo, *col_hi);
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
    pub model: Model,
    /// The reversible reduction log mapping the reduced model back to the input.
    pub reductions: Reductions,
    /// How many outer fixpoint passes the reduction took. A high count on a node relaxation is the
    /// sign of a rule that reduces one row per pass driving the fixpoint. `0` for the
    /// identity/infeasible paths.
    // How many outer fixpoint passes the reduction took. The node-leg drip's tell
    // (binkar10_1's root measured 201 passes when a rule that reduced one row per pass drove the
    // fixpoint). `0` for the identity/infeasible paths.
    pub passes: u32,
    /// How many rows **the dual pin** pinned into equations (`convert_dual_pin`, private). The
    /// correctness test asserts on it to check the rule fired, so it is algorithm-essential state
    /// rather than measurement and stays ungated in a default release build. `0` whenever the rule
    /// is off, which is the default.
    // How many rows **the dual pin** pinned into equations
    // (`convert_dual_pin`, private). This is the lever's **non-vacuity** observable and the
    // correctness gate asserts on it, so it is algorithm-essential state rather than measurement
    // and stays ungated in a default release build (`instrumentation-gating`). `0` whenever the
    // lever is off — which is the carry.
    pub pinned_rows: u32,
    /// Did the **pin fallback** execute? Set when a pinned reduction reached
    /// `Infeasible` and the whole reduction was therefore re-run with the pin off before anything
    /// was reported (see `run_default`, private). Ungated for the same reason as
    /// [`pinned_rows`](Self::pinned_rows): the correctness gate asserts on it, because a guard on a
    /// rare path that silently never fires would pass a status-only test while the hole it was
    /// written for stays open.
    pub pin_fallback: bool,
    /// Substitution pivots the **per-side implied-free test** admitted that the two-sided test
    /// would have refused ([`FillRules::implied_free_per_side`]). `0` whenever it is off.
    // Substitution pivots the **per-side implied-free test** admitted that the
    // two-sided carry would have refused ([`FillRules::implied_free_per_side`]). The lever's
    // non-vacuity observable; `0` whenever it is off, which is the pre-flip carry.
    pub per_side_pivots: u32,
    /// Columns the **dominated-column rule** fixed (`fix_dominated_columns`, private); `0` whenever
    /// it is off.
    // Columns the **dominated-column rule** fixed (`fix_dominated_columns`, private):
    // the lever's non-vacuity observable; `0` whenever it is off, which is the pre-flip carry.
    pub dominated_columns: u32,
    /// Columns the implied-free singleton rule substituted out of an inequality row
    /// (`substitute_free_singletons`, private).
    // Columns the implied-free singleton rule substituted out of an inequality row
    // (`substitute_free_singletons`, private): that lever's non-vacuity observable.
    pub free_singletons: u32,
    /// Columns the MIP mode's simple probing substituted onto a binary member of an equation
    /// (`simple_probing`, private); `0` outside the MIP mode.
    pub probed_columns: u32,
    /// Integer columns the MIP mode fixed as dominated by an identical twin costing no more
    /// (`fix_dominated_twins`, private); `0` outside the MIP mode.
    pub dominated_twins: u32,
    /// Column singletons the MIP mode substituted out of their equation
    /// (`substitute_equation_singletons`, private); `0` outside the MIP mode.
    pub equation_singletons: u32,
    /// Rows the MIP mode rewrote by subtracting an equation whose support they contain
    /// (`cancel_contained_equations`, private); `0` outside the MIP mode.
    pub cancelled_rows: u32,
    /// Inequality rows the MIP mode made equations because a continuous column's locks put an
    /// optimum on them (`pin_by_locks`, private); `0` outside the MIP mode.
    pub lock_pinned_rows: u32,
    /// `≤` rows the MIP mode dropped because another row containing their support implies them
    /// (`drop_implied_rows`, private); `0` outside the MIP mode.
    pub implied_rows: u32,
    /// Columns the MIP mode fixed as dominated by another column whose bound in the moving
    /// direction is free or implied by a row (`fix_dominated_pairs`, private); `0` outside the MIP
    /// mode, and with the rule off ([`DefaultPresolve::dominated_pairs`], the default).
    pub dominated_pairs: u32,
}

impl PresolveResult {
    /// Whether every reduction kept every optimal point of the input. `false` when a rule fired
    /// that keeps an optimum and may drop others: the dual pin, the dominated-column rule, the
    /// dominated twin, the dominated pair, or the pin by locks. A caller that restricts the
    /// reduced model's points by something the reduction did not see, such as an order on
    /// symmetric columns found on the input, asks this before it carries the restriction over:
    /// the optimum such a rule keeps need not be one the restriction keeps.
    #[must_use]
    pub fn keeps_every_optimum(&self) -> bool {
        self.pinned_rows == 0
            && self.dominated_columns == 0
            && self.dominated_twins == 0
            && self.dominated_pairs == 0
            && self.lock_pinned_rows == 0
    }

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
    pub fn stats(&self, orig: &Model) -> PresolveStats {
        PresolveStats {
            rows_before: orig.num_rows(),
            rows_after: self.model.num_rows(),
            cols_before: orig.num_cols(),
            cols_after: self.model.num_cols(),
            nnz_before: orig.nnz(),
            nnz_after: self.model.nnz(),
            fixed_columns: self.reductions.fixed_columns(),
            merged_columns: self.reductions.merged_columns(),
            absorbed_columns: self.reductions.absorbed_columns(),
            passes: self.passes,
            pinned_rows: self.pinned_rows,
            pin_fallback: self.pin_fallback,
            per_side_pivots: self.per_side_pivots,
            dominated_columns: self.dominated_columns,
            free_singletons: self.free_singletons,
            probed_columns: self.probed_columns,
            dominated_twins: self.dominated_twins,
            equation_singletons: self.equation_singletons,
            cancelled_rows: self.cancelled_rows,
            lock_pinned_rows: self.lock_pinned_rows,
            implied_rows: self.implied_rows,
            dominated_pairs: self.dominated_pairs,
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
    /// Outer fixpoint passes the reduction took (the drip's tell).
    pub passes: u32,
    /// Rows **the dual pin** pinned into equations. `0` by default.
    // Rows **the dual pin** pinned into equations — the lever's firing
    // observable. `0` on the carry.
    pub pinned_rows: u32,
    /// Did the pin fallback run? Without this the fallback is invisible from a shipped
    /// binary — `--stats` could report the pin firing but never whether its backstop engaged.
    pub pin_fallback: bool,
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
    /// Columns removed by the duplicate-column merge (see [`DefaultPresolve::dup_cols`]).
    // Columns removed by the duplicate-column merge (see [`DefaultPresolve::dup_cols`]) — the
    // lever's non-vacuity observable.
    pub merged_columns: usize,
    /// Zero-cost singleton columns absorbed into their row's bounds.
    // Zero-cost singleton columns absorbed into their row's bounds — the lever's
    // non-vacuity observable.
    pub absorbed_columns: usize,
    /// Substitution pivots admitted by the per-side implied-free test that the two-sided form
    /// refuses (see [`FillRules::implied_free_per_side`]).
    // Substitution pivots admitted by the per-side implied-free test that the two-sided form
    // refuses (see [`FillRules::implied_free_per_side`]) — that lever's non-vacuity observable.
    pub per_side_pivots: u32,
    /// Columns the dominated-column rule fixed (see [`DefaultPresolve::dominated_cols`]).
    // Columns the dominated-column rule fixed (see [`DefaultPresolve::dominated_cols`]) — that
    // lever's non-vacuity observable.
    pub dominated_columns: u32,
    /// Columns the implied-free singleton rule substituted out of an inequality row
    /// (`substitute_free_singletons`, private).
    // Columns the implied-free singleton rule substituted out of an inequality row
    // (`substitute_free_singletons`, private): that lever's non-vacuity observable.
    pub free_singletons: u32,
    /// Columns the MIP mode's simple probing substituted onto a binary member of an equation
    /// (`simple_probing`, private); `0` outside the MIP mode.
    pub probed_columns: u32,
    /// Integer columns the MIP mode fixed as dominated by an identical twin costing no more
    /// (`fix_dominated_twins`, private); `0` outside the MIP mode.
    pub dominated_twins: u32,
    /// Column singletons the MIP mode substituted out of their equation
    /// (`substitute_equation_singletons`, private); `0` outside the MIP mode.
    pub equation_singletons: u32,
    /// Rows the MIP mode rewrote by subtracting an equation whose support they contain
    /// (`cancel_contained_equations`, private); `0` outside the MIP mode.
    pub cancelled_rows: u32,
    /// Inequality rows the MIP mode made equations because a continuous column's locks put an
    /// optimum on them (`pin_by_locks`, private); `0` outside the MIP mode.
    pub lock_pinned_rows: u32,
    /// `≤` rows the MIP mode dropped because another row containing their support implies them
    /// (`drop_implied_rows`, private); `0` outside the MIP mode.
    pub implied_rows: u32,
    /// Columns the MIP mode fixed as dominated by another column whose bound in the moving
    /// direction is free or implied by a row (`fix_dominated_pairs`, private); `0` outside the MIP
    /// mode, and with the rule off ([`DefaultPresolve::dominated_pairs`], the default).
    pub dominated_pairs: u32,
}

/// What a presolve pass concluded about the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresolveStatus {
    /// The model was reduced (possibly trivially); solve `model` then postsolve.
    Reduced,
    /// Presolve proved the original model infeasible.
    Infeasible,
}

/// A presolve strategy: turn a [`Model`] into a reduced [`Model`] plus a reversible
/// log (ADR 0002 (Pluggable strategies), statically dispatched). Built-ins are [`IdentityPresolve`] and
/// [`DefaultPresolve`]; external users can supply their own.
pub trait Presolver {
    /// Run the strategy on `lp`, returning the reduced model and its log.
    fn presolve(&self, lp: &Model) -> PresolveResult;
}

/// The no-op presolve: returns the model untouched with an identity log. Serves
/// as the oracle the reducing strategies are checked against — solving the
/// identity-presolved model and postsolving must reproduce a plain solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityPresolve;

impl Presolver for IdentityPresolve {
    fn presolve(&self, lp: &Model) -> PresolveResult {
        PresolveResult {
            status: PresolveStatus::Reduced,
            model: lp.clone(),
            reductions: Reductions::identity(lp.num_cols()),
            passes: 0,
            pinned_rows: 0,
            pin_fallback: false,
            per_side_pivots: 0,
            dominated_columns: 0,
            free_singletons: 0,
            probed_columns: 0,
            dominated_twins: 0,
            equation_singletons: 0,
            cancelled_rows: 0,
            lock_pinned_rows: 0,
            implied_rows: 0,
            dominated_pairs: 0,
        }
    }
}

/// The baseline reduction set (presolve applies transformations before the search to shrink and tighten the model),
/// extended with doubleton-equation substitution and dominated-constraint removal:
///
/// 1. **Bound tightening** by constraint propagation.
/// 2. **Fixed columns** (`lower == upper`) removed with value logged.
/// 3. **Empty rows** dropped (redundant or infeasible).
/// 4. **Singleton rows** folded into column bounds and dropped.
/// 5. **Equality substitution** — an equality `a·x_p + Σ_k b_k·x_k = rhs` eliminates one pivot
///    `x_p`: `x_p = (rhs − Σ_k b_k·x_k)/a`. Every row touching `x_p` folds the deps in and
///    subtracts the constant from its bounds; the objective is adjusted (`obj_offset += c_p·rhs/a`,
///    `col_obj[k] −= c_p·b_k/a`). A **doubleton** (two nonzeros) keeps the pivot's box as a bound
///    on the lone dep; a longer **aggregator / free-column** row substitutes only a free /
///    implied-free pivot (so no box is lost). Both are gated by a fill cap — a smaller model is not
///    always a faster one, so a densifying substitution is skipped. The step is logged for
///    postsolve.
/// 6. **Dominated constraints** — rows whose full activity interval lies inside
///    `[row_lo, row_hi]` are always satisfied and dropped.
///
/// All removals are logged reversibly; bound tightening needs no log entry.
///
/// ## The aggregator seam (ADR 0002 (Pluggable strategies))
///
/// Equality substitution defaults to **doubletons only** (two-nonzero rows). The longer
/// **aggregator / free-column** substitution is *opt-in* via [`DefaultPresolve::with_aggregator`]:
/// it cuts simplex iterations, but the substituted model can factorize more expensively per pivot,
/// so it can make the solve slower overall. Kept behind the seam so it is ready to turn on once the
/// per-pivot factorization cost drops.
// 5. **Equality substitution** — an equality `a·x_p + Σ_k b_k·x_k = rhs`
//    eliminates one pivot `x_p`: `x_p = (rhs − Σ_k b_k·x_k)/a`. Every row
//    touching `x_p` folds the deps in and subtracts the constant from its
//    bounds; the objective is adjusted (`obj_offset += c_p·rhs/a`,
//    `col_obj[k] −= c_p·b_k/a`). A **doubleton** (two nonzeros) keeps the
//    pivot's box as a bound on the lone dep; a longer **aggregator / free-column**
//    row substitutes only a free / implied-free pivot (so no box is lost). Both
//    are gated by a fill cap — reduction count ≠ wall win, so a densifying
//    substitution is skipped. The step is logged for postsolve.
//
// Equality substitution defaults to **doubletons only** (two-nonzero rows). The
// longer **aggregator / free-column** substitution is *opt-in* via
// [`DefaultPresolve::with_aggregator`]: measured,
// cuts simplex iterations but is **net-negative on wall time** on the current
// sparse-LU at every fill-guard setting — the substituted model factorizes more
// expensively per pivot (`ganges` 1.77×→2.54× wall, `greenbea` no gain over
// doubletons), the "reduction count ≠ wall win" trap. Kept behind the seam so it
// is ready to flip on once the per-pivot factorization cost drops (Forrest–Tomlin
// / Markowitz ordering) makes the iteration win cashable.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DefaultPresolve {
    /// Enable the longer aggregator / free-column equality substitution (default
    /// off — doubletons only; see the type docs for the measured rationale).
    aggregator: bool,
    /// Fill discipline for equality substitution. Defaults to the **strict** rules
    /// ([`FillRules::strict`]); [`with_aggregator_fill`](DefaultPresolve::with_aggregator_fill)
    /// supplies a HiGHS-grade looser cap so the aggregator actually fires.
    fill: FillRules,
    /// **multi-substitution-per-pass.** When `true`, the substitution phase greedily applies
    /// **every** currently-eligible equality substitution per outer fixpoint pass (re-scanning from
    /// row 0 after each) instead of one per pass. One substitution per pass can take hundreds of
    /// passes on a model with many substitutions, and every pass pays its O(m)/O(E) phases; this
    /// cuts the pass count. Not byte-identical when the fill-cap is active: admissibility is
    /// state-dependent, so the reduction ORDER changes and the reduced LP may differ by a reduction
    /// or two, though the optimum is the same. Default `false`.
    // **multi-substitution-per-pass.** When `true`, the substitution phase greedily applies
    // **every** currently-eligible equality substitution per outer fixpoint pass (re-scanning
    // from row 0 after each, exactly the measured prototype) instead of one per pass. This is
    // the pass-count lever: the aggregator's one-per-pass fixpoint explodes 101→470 passes on
    // greenbea cap5 and multiplies every per-pass O(m)/O(E) phase ~4.65×; multi-substitution cuts
    // it to 6 passes / ~3.5× presolve wall (≈ strict/HiGHS-parity cost). NOT byte-identical when
    // the fill-cap is active: admissibility is state-dependent, so the reduction ORDER changes
    // and the reduced LP may differ by a reduction or two (measured: same objective bits,
    // 1481-vs-1482 rows) — a same-optimum semantics change (Category-B), gated before any
    // default. Default `false` (the carry).
    multi_substitution: bool,
    /// **per-instance aggregator gate.** `Some(threshold)` keeps the aggressive aggregator
    /// reduction only when its **total** row-reduction fraction — `(rows_before −
    /// rows_after_aggregator) / rows_before` — clears `threshold`; otherwise it **reverts to the
    /// byte-identical strict result**, so a low-reduction instance, whose substitutions inflate
    /// iterations without buying enough model shrink, takes zero risk. The gate is **post-hoc**: no
    /// static pre-presolve signal (`m`, `n`, `n/m`) separates winners from losers, so it runs the
    /// aggressive presolve and gates on the *achieved* reduction. It reads that reduction off the
    /// **aggressive pass alone** — deliberately not the theoretically sharper *incremental*
    /// (aggressive-vs-doubleton) discriminator, whose doubleton baseline needs a second strict
    /// presolve that costs more than the win it protects — so a kept instance gets its full win
    /// with no redundant pass. `None` (the default) leaves the configured aggregator ungated. Only
    /// active when [`aggregator`](Self::aggregator) is on.
    // **per-instance aggregator gate.** `Some(threshold)` keeps the aggressive aggregator
    // reduction only when its **total** row-reduction fraction — `(rows_before − rows_after_aggregator)
    // / rows_before` — clears `threshold`; otherwise it **reverts to the byte-identical carry-strict
    // result**, so a low-reduction instance (csched007/degen3, whose substitutions inflate iterations
    // without buying enough model shrink) takes zero risk. The gate is **post-hoc**: no static
    // pre-presolve signal (`m`, `n`, `n/m`) separates winners from losers, so it runs the
    // aggressive presolve and gates on the *achieved* reduction. It reads that reduction off the
    // **aggressive pass alone** — deliberately NOT the theoretically sharper *incremental*
    // (aggressive-vs-doubleton) discriminator, whose doubleton baseline needs a second strict presolve
    // that costs more than the win it protects; total reduction ranks identically across the
    // affected Sprint members (greenbea 38% > scfxm2 25% > 25fv47 13% > degen3 2.3% > csched007 1.7%),
    // so a KEEP instance cashes its full win with no redundant pass. `None` (the default) leaves the
    // configured aggregator ungated. Only active when [`aggregator`](Self::aggregator) is on.
    pub(crate) aggregator_row_gate: Option<f64>,
    /// **drain cursor** (`true` — **the compiled default** since
    /// ADR 0018 (The multi-substitution drain resumes at a cursor (no rescan-from-0))): resume the
    /// multi-substitution drain at the last substituted row instead of rescanning from row 0 per
    /// acceptance — the rescan was an accidental quadratic; a row behind the cursor made newly
    /// eligible by cancellation is caught by the next outer fixpoint pass, so the reduction power
    /// converges to the same fixpoint family while the substitution ORDER can differ (the optimum
    /// is the same). `false` (via [`drain_cursor`](Self::drain_cursor) / `lp.simplex.presolve.drain
    /// = "rescan"`) restores the rescan. No effect in single-substitution mode.
    // **drain cursor** (`true` — **the compiled default** since ADR 0018 (The multi-substitution drain resumes at a cursor (no rescan-from-0)); ship-gate won at
    // Sprint-ON B/A 0.8987, greenbea −28% iteration-identical): resume the multi-substitution
    // drain at the last substituted row instead of rescanning from row 0 per acceptance — the
    // rescan was an accidental quadratic (26.6% of greenbea's wall after ADR 0016 (The default
    // INVERT backend is the peel+bump kernel) and ADR 0017 (The refactorize trigger is the
    // synthetic clock (α = 2) by default)); a row behind the cursor made newly eligible by
    // cancellation is caught by the next outer fixpoint pass, so the reduction power converges to the same fixpoint family while the substitution
    // ORDER can differ (same-optimum-gated; 11/12 golden instances byte-identical, ganges
    // settles 7 rows FURTHER reduced). `false` (via [`drain_cursor`](Self::drain_cursor) /
    // `lp.simplex.presolve.drain = "rescan"`) is the pre-carry, the A arm of history. No effect in
    // single-substitution mode.
    pub(crate) drain_cursor: bool,
    /// **implied-bound width bar.** `Some(bar)` suppresses **materializing** an implied bound
    /// (bound-propagation phase only) that would turn a previously **infinite** column side finite
    /// while leaving a box wider than `bar`. Such a bound is redundant for the solver — it is
    /// implied by the rows — but its finite far side turns a one-sided column into a boxed one, and
    /// the BoundFlip phase-1 handoff then re-seats it at whichever bound the dual demands, which
    /// can multiply the phase-2 entry load. Suppressing at DERIVATION time keeps every downstream
    /// consumer (the dominated-constraint drop, implied-free pivots, activity bounds) consistent by
    /// construction — the bound simply never exists, so nothing can have used it. Singleton-row
    /// folds are NOT affected (those are real constraints, not implications). `None` (default) is
    /// byte-identical to presolve without the bar.
    // **implied-bound width bar.** `Some(bar)` suppresses **materializing** an implied
    // bound (bound-propagation phase only) that would turn a previously **infinite** column side
    // finite while leaving a box wider than `bar`. Such a bound is redundant for the solver — it
    // is implied by the rows — but its finite far side turns a one-sided column into a boxed one,
    // and the BoundFlip phase-1 handoff then re-seats it at whichever bound the dual demands: on
    // greenbea the shipped presolve manufactures 3339 boxed columns (raw model: 290) whose
    // decisive far-bound seats inject ~10× HiGHS's entire phase-2 entry load.
    // Suppressing at DERIVATION time keeps every downstream
    // consumer (the dominated-constraint drop, implied-free pivots, activity bounds) consistent by
    // construction — the bound simply never exists, so nothing can have used it. Singleton-row
    // folds are NOT affected (those are real constraints, not implications). `None` (default) is
    // the byte-identical carry.
    pub(crate) implied_width_bar: Option<f64>,
    /// **revert-path substitution mode** (`false` by default, byte-identical). The aggregator
    /// gate's revert path re-runs presolve pinned to `DefaultPresolve::default()`'s
    /// **single-substitution** fixpoint: one doubleton substitution per outer pass, every rule
    /// re-swept per pass. On node-relaxation shapes that can take hundreds of passes to drain
    /// substitutions the multi-substitution drain clears in two. With this on, the revert path
    /// inherits the shipped [`multi_substitution`](Self::multi_substitution) +
    /// [`drain_cursor`](Self::drain_cursor) drain, still under the strict fill rules, so the revert
    /// path's zero-fill-risk character is unchanged. The order of reductions may differ; the
    /// optimum does not.
    // **revert-arm substitution mode** (`false` — the byte-identical carry). The
    // gate's REVERT arm re-runs presolve pinned to `DefaultPresolve::default()`'s
    // **single-substitution** fixpoint: one doubleton substitution per outer pass, every rule
    // re-swept per pass. On B&B-node shapes that is the **fixpoint drip** — binkar10_1's root
    // (aggressive reduction 19.5% < the 0.20 gate → REVERT) measured **201 passes, 98.7 ms**
    // to drain 200 doubleton substitutions the aggressive arm's multi-sub drained in 2 passes.
    // With this on, the revert arm inherits the shipped
    // [`multi_substitution`](Self::multi_substitution) + [`drain_cursor`](Self::drain_cursor)
    // drain — the machinery already same-optimum-gated on the aggressive path — still under the
    // strict carry fill rules, so the revert arm's zero-fill-risk character is unchanged. A
    // same-optimum (order-may-differ) semantics change, gated two-arm.
    pub(crate) revert_multi_sub: bool,
    /// **parallel-row merge** (`false` by default, byte-identical). Generalizes the
    /// dependent-equation rule to ALL row types: two live rows with identical support and
    /// proportional coefficients (`a_i = λ·a_j`) constrain the same linear form, so row `i` folds
    /// into row `j` by **bound intersection** (`[lo_j, hi_j] ∩ [lo_i, hi_i]/λ`, sides swapped for
    /// `λ < 0`); an empty intersection is infeasibility. Classic LP test sets have almost no such
    /// pairs; node relaxations of MIPs can carry hundreds of duplicate inequality pairs an
    /// equality-only rule cannot see. When on, this rule **replaces** the equality-only
    /// dependent-equation pass (equality pairs are the point-intersection special case). Same
    /// optimum.
    // **parallel-row merge** (`false` — the byte-identical carry). Generalizes the
    // dependent-equation rule to ALL row types: two live rows with identical support and
    // proportional coefficients (`a_i = λ·a_j`) constrain the same linear form, so row `i`
    // folds into row `j` by **bound intersection** (`[lo_j, hi_j] ∩ [lo_i, hi_i]/λ`, sides
    // swapped for `λ < 0`); an empty intersection is infeasibility. The verdict measured
    // this "a near-no-op" — on the classic Netlib heavies, which have ~no such pairs; the
    // B&B-node corpus is the regime it was built for: ic97_potential's root carries **523
    // duplicate inequality pairs** our equality-only rule cannot see (HiGHS removes exactly
    // those). When on, this rule **replaces** the
    // equality-only dependent-equation pass (equality pairs are the point-intersection
    // special case). Same-optimum class, gated two-arm.
    pub(crate) parallel_rows: bool,
    /// **Duplicate-column merge** (`false` by default, byte-identical). The *column* half of
    /// duplicate elimination: two live columns with identical row support and proportional
    /// coefficients (`a_k = λ·a_j`) whose objective coefficients are proportional by the **same**
    /// scalar (`c_k = λ·c_j`) move the model along one combined direction `z = x_j + λ·x_k`. Column
    /// `k` folds into `j` by **bound addition** (`[lo_j, hi_j] + λ·[lo_k, hi_k]`, sides swapped for
    /// `λ < 0`) — a Minkowski sum, so any feasible `z` splits back into feasible `(x_j, x_k)` and
    /// postsolve is total. Objective proportionality is required exactly because a mismatch makes
    /// one direction strictly better (that is the *dominated*-column case, a different rule,
    /// deliberately not built here). Same optimum (the split picks one of many optima).
    // **Duplicate-column merge** (`false` — the byte-identical carry). The *column* half of
    // duplicate elimination, as HiGHS does it, and the one presolve rung the June audit left
    // unbuilt (greenbea carries ~160 duplicate-column pairs, the row half measured 0 pairs there):
    // two live columns with identical row support and proportional coefficients (`a_k = λ·a_j`)
    // whose objective coefficients are proportional by the **same** scalar (`c_k = λ·c_j`) move
    // the model along one combined direction `z = x_j + λ·x_k`. Column `k` folds into `j` by
    // **bound addition** (`[lo_j, hi_j] + λ·[lo_k, hi_k]`, sides swapped for `λ < 0`) — a
    // Minkowski sum, so any feasible `z` splits back into feasible `(x_j, x_k)` and postsolve is
    // total. Objective proportionality is required exactly because a mismatch makes one direction
    // strictly better (that is the *dominated*-column case, a different rule, deliberately not
    // built here). Same-optimum class (the split picks one of many optima), gated two-arm.
    pub(crate) dup_cols: bool,
    /// Absorb zero-cost singleton columns into their row's bounds. Default `false`.
    pub(crate) absorb_slack_cols: bool,
    /// **Bound propagation to a fixpoint** within each pass: repeat the row sweep while the last
    /// sweep closed a column's box, up to
    /// [`PROPAGATION_SWEEP_CAP`] sweeps. `false` (one sweep a pass) in every constructor, the
    /// shipped preset included.
    // One Gauss-Seidel sweep visits rows in index order, so a bound tightened by a later row
    // reaches an earlier row only on the next pass, and only if another rule keeps the outer loop
    // going: the reduced model then depends on the order the rows are written in. A fixpoint
    // sweep removes the part of that dependence propagation causes.
    pub(crate) propagation_fixpoint: bool,
    /// **dominated columns** (`fix_dominated_columns`, private): fix a column whose reduced cost
    /// cannot change sign over the implied row-dual box at the bound that sign favours. `false` in
    /// `default()` / the presets; `true` in [`shipped()`](Self::shipped).
    // **dominated columns** (`fix_dominated_columns`, private): fix a column whose reduced cost
    // cannot change sign over the implied row-dual box at the bound that sign favours. `false` in
    // `default()` / the presets (the byte-identical carry); `true` in
    // [`shipped()`](Self::shipped).
    pub(crate) dominated_cols: bool,
    /// **dominated columns, the pairwise form** (`fix_dominated_pairs`, private; the MIP mode
    /// only): fix a column another column dominates, where the dominator's bound in the moving
    /// direction is infinite or implied by one row. `false` everywhere, the shipped preset
    /// included: its MILP gate read the twenty-member cross-section inside its null, with one
    /// member three times as fast and another three times as slow.
    dominated_pairs: bool,
    pub(crate) free_singleton: bool,
    /// **implied column-bound layer** (`false` — byte-identical to presolve without it). Keeps
    /// propagation-derived column bounds in a SEPARATE layer (`impl_col_lower`/`impl_col_upper`)
    /// instead of materializing them into the model's own bounds, and consumes that layer in the
    /// implied-free pivot test in its per-side form (`explicit side infinite` OR `implied side at
    /// least as tight`), which sees bounds implied by **every** row a column appears in rather than
    /// the pivot row's own deps. Two things follow: the aggregator reaches candidates it otherwise
    /// rejects for lack of a row-local box, and the reduced model keeps the raw model's box
    /// geometry instead of manufacturing boxes for the BFRT to flip — presolve box geometry matters
    /// to the solve. A bound a downstream reduction actually **consumes** is seated into the model
    /// at that moment (`seat_implied`), so nothing leans on a box the solver cannot see. **Subsumes
    /// [`implied_width_bar`](Self::implied_width_bar)** with the layer on no infinite side is ever
    /// materialized, so the width bar has nothing left to bar. The bar is ignored under **either**
    /// non-`Off` mode: `Admit` seats exactly as the default does (so there is no suppression
    /// decision to make) and `Full` shields every infinite side unconditionally (so a width test
    /// would only weaken it).
    // **implied column-bound layer** (`false` — the byte-identical carry). Keeps
    // propagation-derived column bounds in a SEPARATE layer (`impl_col_lower`/`impl_col_upper`,
    // the same layered structure HiGHS keeps) instead of materializing them into the model's own
    // bounds, and consumes that layer in the implied-free pivot test — HiGHS's per-side form
    // (`explicit side infinite` OR `implied side at least as tight`), which sees bounds implied
    // by **every** row a column appears in rather than the pivot row's own deps. Two things
    // follow: the aggregator reaches candidates it currently rejects for lack of a row-local
    // box (greenbea's measured 122-row admissibility gap), and the reduced model keeps the raw
    // model's box geometry instead of manufacturing boxes for the BFRT to flip — presolve box
    // geometry is load-bearing. A bound a downstream reduction actually **consumes** is seated
    // into the model at that moment (`seat_implied`), so nothing leans on a box the solver cannot
    // see. **Subsumes [`implied_width_bar`](Self::implied_width_bar)** with the layer on no
    // infinite side is ever materialized, so the width bar has nothing left to bar. The bar is
    // ignored under **either** non-`Off` mode: `Admit` seats exactly as the carry does (so there
    // is no suppression decision to make) and `Full` shields every infinite side unconditionally
    // (so a width test would only weaken it).
    pub(crate) implied_layer: ImpliedLayer,
    /// **Lone-infinite implied bounds** (`lp.simplex.presolve.implied.lone_infinite`): with the
    /// layer on, record a member's implied bound even when that member is the row's ONE unbounded
    /// contributor on that side, kept in the layer and never materialized. Without it, the residual
    /// reads `±∞` as soon as any member, itself included, is unbounded, so a `[0, ∞)` column whose
    /// lower bound is implied by its own row is never admitted as implied free. `true` in
    /// [`Self::shipped`] since
    /// ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's).
    // **Lone-infinite implied bounds** (`lp.simplex.presolve.implied.lone_infinite`): with the layer on,
    // record a member's implied bound even when that member is the row's ONE unbounded
    // contributor on that side — HiGHS's single-infinite-contributor rule, kept in the layer and
    // never materialized. The carry's residual reads `±∞` as soon as any member, itself
    // included, is unbounded, so a `[0, ∞)` column whose lower bound is implied by its own row
    // (gen1: 251 such columns, every row's sole negative member) is never admitted as implied
    // free. `true` in [`Self::shipped`] since ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's); `false` is the pre-flip carry.
    pub(crate) implied_lone_infinite: bool,
    /// Size floor for the duplicate-column merge: the rule engages only when the INPUT model has at
    /// least this many rows (`None` ⇒ the compiled [`DUP_COLS_MIN_ROWS`], 1200). Below it, the
    /// rule's candidate scan costs more than its merges save. Same class as the DSE-sustain `m ≥
    /// 600` gate: a compiled constant. Tests pin `Some(0)` to reach the rule on small fixtures.
    // Size floor for the duplicate-column merge: the rule engages only when the INPUT model has
    // at least this many rows (`None` ⇒ the compiled [`DUP_COLS_MIN_ROWS`], 1200). The floor is
    // a measured knee, not a tuning dodge — three 20-cycle ABBAs put the rule's prize at
    // zero-to-negative below it (the B&B-node cells pay the O(nnz) candidate scan for ZERO
    // merges; 25fv47 (m 821) pays +61 iterations for its 2 merges, 1.029–1.050; sctap2 (m 1090)
    // 1.012+) while every measured winner (greenbea 0.906, the cross-section 0.985) sits above
    // it. Same class as the `` DSE-sustain `m ≥ 600` gate: a compiled constant, plain
    // einheit. Tests pin `Some(0)` to reach the rule on small fixtures.
    dup_cols_min_rows: Option<usize>,
    /// **the dual pin** (`false` by default, byte-identical). Maintains the implied **row-dual**
    /// bound layer and rewrites a row whose dual is provably one-signed into an equation in place,
    /// per `convert_dual_pin` (private). Nothing is removed, so postsolve is untouched; what
    /// changes is that the equality-gated doubleton and aggregator rules acquire candidates on a
    /// model that had none — on a model of inequality rows the substitution phase is otherwise
    /// completely inert. The rule fires on few models, so it is surgical rather than broad. Like
    /// the parallel-row (ADR 0022 (the generalized parallel-row merge, default on)) and
    /// duplicate-column
    /// (ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor)) rules it
    /// **deactivates after a dry pass**, so a model it cannot help pays one O(nnz) sweep in total,
    /// not one per fixpoint pass.
    // **the dual pin** (`false` — the byte-identical carry). Maintains the implied
    // **row-dual** bound layer (the same layered structure HiGHS keeps) and rewrites a row
    // whose dual is provably one-signed into an equation in place, per
    // `convert_dual_pin` (private). Nothing is removed, so postsolve is untouched; what changes
    // is that the equality-gated doubleton and aggregator rules acquire candidates on a model
    // that had none. This is the only route into 80bau3b, whose 2227 `G` + 35 `L` rows leave our
    // substitution phase **completely inert** — every fill cap and gate setting returns the
    // identical 2021 rows. Measured admissions: 74
    // rows on 80bau3b, **zero** on all nine other suite cells, so the rule is surgical rather
    // than broad. Like the parallel-row (ADR 0022 (the generalized parallel-row merge, default on)) and duplicate-column (ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor)) rules it
    // **deactivates after a dry pass**, so a cell it cannot help pays one O(nnz) sweep in total,
    // not one per fixpoint pass.
    dual_pin: bool,
    /// **Run the dual pin on EVERY fixpoint pass instead of only the first** (`false`, the
    /// shipped shape). The first pass reads exact model data; later passes read operands already
    /// rewritten by substitution folds, so only they carry an input-drift exposure — and they were
    /// measured to buy **zero** additional reduction (61 first-pass pins on 80bau3b reach the same
    /// reduced model as all 74). `true` restores the fixpoint form for the gate's zero-cost
    /// assertion, and re-arms the threshold criterion the restriction retires.
    dual_pin_all_passes: bool,
    /// **The MIP mode** — `Some(int_tol)` makes the reduction preserve the model's **integer**
    /// solutions rather than only its LP optimum; `None` (the default) is the LP presolve. The
    /// mode reads the input's `col_type` and acts only on integer columns, so a model with none
    /// presolves byte-identically with the mode on or off. On a model with integer columns:
    ///
    /// - every bound of an integer column is rounded inward to the nearest integer within
    ///   `int_tol` — the input's bounds, and every bound a reduction derives — and an integer
    ///   column whose box then holds no integer proves the model infeasible;
    /// - an integer column is a substitution pivot only when every other member of the row is
    ///   integer and every coefficient and the right-hand side are integral multiples of its own,
    ///   so that it is an integral combination of integers;
    /// - a duplicate-column pair with an integer member merges only when every value of the merged
    ///   column splits back into integral parts: two integer columns at an integral ratio whose
    ///   image has no holes, or an integer and a continuous column whose continuous range covers
    ///   the integer's gaps;
    /// - an integer column is never an absorbed slack and never an implied-free singleton: each
    ///   replaces the column by an interval that an integral point of the reduced model need not
    ///   map back to integrally;
    /// - the dual pin and the dominated-column rule derive the row-dual box from the continuous
    ///   columns' dual constraints only. Fixing the integer columns at an optimal point leaves an
    ///   LP over the continuous ones, and its duals satisfy every bound so derived, so a row the
    ///   box proves tight is tight at every optimum and a column the box proves dominated can be
    ///   fixed at the bound it favours without losing an optimum.
    ///
    /// A bound a reduction DERIVES for an integer column is widened before it is rounded, by the
    /// row side's feasibility allowance (`feas_tol · max(1, |side|)`) and a relative rounding
    /// allowance ([`INT_ROUNDING_REL`] of everything the side summed), both over `|a|`: the
    /// arithmetic that derived it can put a true integer bound a little below the integer, and
    /// rounding would then cut a feasible point. The input's own bounds are exact and are rounded
    /// as given.
    ///
    /// The conditions are those of Achterberg, Bixby, Gu, Rothberg & Weninger, "Presolve reductions
    /// in mixed integer programming", INFORMS J. Computing 32 (2020) (§4.2 rounding, §4.5
    /// substitution, §6.3 parallel columns, §7.5 for why the LP-duality rules need a restricted
    /// form). Every other rule is valid as it stands on a model with integer columns. The pair is
    /// `(int_tol, feas_tol)`.
    integer_tol: Option<(f64, f64)>,
}

/// **implied column-bound layer mode.** Selects how far the layer goes: whether it only
/// feeds the implied-free predicate, or also keeps its bounds out of the model the solver sees.
///
/// The two halves are separable and were measured separately, because the probe found they pull in
/// opposite directions — the predicate half buys reductions, the geometry half buys HiGHS's
/// bound-flip rate and costs iterations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ImpliedLayer {
    /// No layer — byte-identical to presolve without it. Propagation materializes as it always has.
    // No layer — the byte-identical carry. Propagation materializes as it always has.
    #[default]
    Off,
    /// **Admissibility only.** The layer is maintained and consumed by the implied-free predicate,
    /// but every derived bound is ALSO seated into the model exactly as the default seats it, so
    /// the emitted box geometry is unchanged. Sound because a seated bound is one the rows imply:
    /// the per-side test then reads `implied >= explicit` precisely on the columns whose explicit
    /// bound really is redundant, and rejects the rest.
    // **Admissibility only.** The layer is maintained and consumed by the implied-free predicate,
    // but every derived bound is ALSO seated into the model exactly as the carry seats it, so the
    // emitted box geometry is unchanged. Sound because a seated bound is one the rows imply: the
    // per-side test then reads `implied >= explicit` precisely on the columns whose explicit bound
    // really is redundant, and rejects the rest.
    Admit,
    /// **Admissibility plus geometry.** As `Admit`, and additionally a derived bound that would turn
    /// an INFINITE side finite is kept out of the model — the materialization that manufactures
    /// boxes. Bounds a downstream reduction consumes are seated at that moment (`seat_implied`).
    Full,
}

impl ImpliedLayer {
    /// Is the layer maintained at all?
    #[must_use]
    pub(crate) fn is_on(self) -> bool {
        !matches!(self, ImpliedLayer::Off)
    }

    /// Does a derived bound stay out of the model when it would turn an infinite side finite?
    #[must_use]
    pub(crate) fn shields_geometry(self) -> bool {
        matches!(self, ImpliedLayer::Full)
    }
}

/// Fill discipline for equality substitution (doubleton and aggregator). Equality substitution
/// fills the LU factors (the dominant per-pivot cost), so a smaller model is not always a faster
/// one — these caps trade reduction against fill.
///
/// The **strict** default (`cap = 0`, `max_row_fill = 1`) admits only fill-neutral folds — it is
/// what the doubleton reduction shipped with, and it throttles the aggregator to almost nothing. A
/// far looser net cap (`+10`) that skips the check entirely for length-2 rows is common practice;
/// [`with_aggregator_fill`](DefaultPresolve::with_aggregator_fill) exposes it
/// (ADR 0002 (Pluggable strategies)).
// Fill discipline for equality substitution (doubleton and aggregator). Equality
// substitution fills the LU factors (the dominant per-pivot cost), so reduction
// count ≠ wall win — these caps trade reduction against fill.
// The **strict** default (`cap = 0`, `max_row_fill = 1`) admits only fill-neutral
// folds — it is what the doubleton seam shipped with, and it throttles the
// aggregator to almost nothing (greenbea −11 rows vs HiGHS's −547). HiGHS's
// aggregator ships a far looser net cap (`+10`) and skips the check entirely for
// length-2 rows; the [`with_aggregator_fill`](DefaultPresolve::with_aggregator_fill)
// lever exposes that so the aggregator reaches HiGHS-grade reduction — measured
// against the broad-9 wall before any default flip (ADR 0002 (Pluggable strategies)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FillRules {
    /// Maximum *net* new nonzeros a substitution may add matrix-wide (HiGHS default `+10`).
    pub cap: isize,
    /// Maximum *new* nonzeros a substitution may add to any **single** row — the dense-row
    /// LU guard (`ganges` pathology). HiGHS skips this for length-2 rows.
    pub max_row_fill: usize,
    /// **doubleton fill exemption.** When `true`, a **doubleton** substitution (a 2-nonzero
    /// equality row) bypasses the matrix-wide [`cap`](Self::cap), as the standard
    /// doubleton-equation reduction does: a doubleton adds at most one nonzero per touched row by
    /// construction, so the dense-row pathology cannot occur, and only the matrix-wide cap ever
    /// rejected them. Under `cap = 0` almost no doubleton equality is removed. `false` in
    /// `default()` / `strict()`; **`true` in [`shipped()`](DefaultPresolve::shipped) since
    /// ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default)**
    /// (`lp.simplex.presolve.doubleton_fill_cap = true` restores the cap).
    // **doubleton fill exemption.** When `true`, a **doubleton** substitution (a 2-nonzero
    // equality row) bypasses the matrix-wide [`cap`](Self::cap) — matching HiGHS's
    // doubleton-equation reduction, which applies no net-fill cap to doubleton equations (a
    // doubleton adds at most one nonzero per touched row by construction, so the dense-row
    // pathology cannot occur; only the matrix-wide cap ever rejected them). The ablation measured
    // the cost of the cap: degen3 holds 91 static doubleton equalities, HiGHS's doubleton removes
    // 88, ours (capped at `cap = 0` on the
    // gate's REVERT path) removes almost none. `false` in `default()` / `strict()`; **`true` in
    // [`shipped()`](DefaultPresolve::shipped) since ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default)** (Cruise 0.8641;
    // `lp.simplex.presolve.doubleton_fill_cap = true` restores the pre-flip carry).
    pub doubleton_uncapped: bool,
    /// **per-side implied-free admission.** The substitution pivot's implied box is derived from
    /// its equality row and the deps' boxes, one side at a time: the lower side is implied when the
    /// deps' activity bounds it at least as tightly as the explicit lower bound *or* the explicit
    /// lower bound is infinite, and the upper side symmetrically. `false` is the two-sided form,
    /// which refuses any candidate whose deps' activity is unbounded on *either* end — including
    /// the end whose explicit bound is itself infinite and so needs nothing implied. That refusal
    /// is what kept every implied-free column singleton with a cost out of reach: in `aᵀx − n + p =
    /// b` with `a ≥ 0`, `x ≥ 0`, `b < 0`, the activity of the rest is `[0, ∞)`, so `n ≥ −b > 0` is
    /// implied and `n`'s upper side is explicitly infinite — the Andersen & Andersen (1995)
    /// implied-free column singleton, which the two-sided test cannot see because `act_max = ∞`.
    /// Per side, the row folds into `n`'s substitution (its cost transfers to the deps) and the row
    /// leaves the model; the empty column that can be left behind is fixed by the empty-column rule
    /// this flag also arms. `false` in `default()` / `strict()`; `true` in
    /// [`shipped()`](DefaultPresolve::shipped) (`lp.simplex.presolve.implied.free = "two_sided"`
    /// restores the two-sided form).
    // **per-side implied-free admission.** The substitution pivot's implied box is derived
    // from its equality row and the deps' boxes, one side at a time: the lower side is implied
    // when the deps' activity bounds it at least as tightly as the explicit lower bound *or* the
    // explicit lower bound is infinite, and the upper side symmetrically. `false` is the carry's
    // two-sided form, which refuses any candidate whose deps' activity is unbounded on *either*
    // end — including the end whose explicit bound is itself infinite and so needs nothing
    // implied. That refusal is what kept every implied-free column singleton with a cost out of
    // reach: in `aᵀx − n + p = b` with `a ≥ 0`, `x ≥ 0`, `b < 0`, the activity of the rest is
    // `[0, ∞)`, so `n ≥ −b > 0` is implied and `n`'s upper side is explicitly infinite — the
    // Andersen & Andersen (1995) implied-free column singleton, which the two-sided test cannot
    // see because `act_max = ∞`. Per side, the row folds into `n`'s substitution (its cost
    // transfers to the deps) and the row leaves the model; the empty column that can be left
    // behind is fixed by the empty-column rule this flag also arms. `false` in `default()` /
    // `strict()`; `true` in [`shipped()`](DefaultPresolve::shipped)
    // (`lp.simplex.presolve.implied.free = "two_sided"` restores the pre-flip carry).
    pub implied_free_per_side: bool,
    /// **Substitution that keeps its row** (MIP mode only). A continuous pivot of a longer
    /// equality row that is *not* implied free is substituted out all the same, and the row stays
    /// as the bound its box puts on the rest: from `a·x_p + Σ b_k x_k = rhs` with
    /// `x_p ∈ [lo_p, hi_p]`, the row becomes `rhs − a·hi_p ≤ Σ b_k x_k ≤ rhs − a·lo_p` (sides by
    /// the sign of `a`). The column leaves the model and the row loses one entry; postsolve
    /// recovers `x_p` from the equation as for any substitution. A flow balance
    /// `s_{t−1} + x_t − s_t = d_t` substituted this way through its stock column turns the chain
    /// into cumulative-demand rows. Guarded as the field guards it: a column with a cost only when
    /// it is a singleton, at most
    /// [`KEEP_ROW_MAX_COL_ROWS`] rows in the pivot's column, at most [`KEEP_ROW_FILL`] net new
    /// nonzeros, and none at all for a pivot with a variable bound (a two-entry row with an
    /// integer column), whose flows the c-MIR and flow cover separators aggregate through. `false`
    /// in every constructor; einheit-mip turns it on (ADR 0305, presolve substitution keeps its row
    /// by default).
    pub keep_row: bool,
}

/// [`FillRules::keep_row`]: the most live rows a non-implied-free pivot's column may sit in.
/// The field's guard (popso: 8); not fitted.
pub const KEEP_ROW_MAX_COL_ROWS: usize = 8;

/// [`FillRules::keep_row`]: the most net new nonzeros a substitution that keeps its row may add.
/// The field's default fill-in limit for a continuous column (popso: 8); not fitted.
pub const KEEP_ROW_FILL: isize = 8;

impl FillRules {
    /// The strict, fill-neutral rules the doubleton seam shipped with (`cap = 0`,
    /// `max_row_fill = 1`). Keeps the substituted matrix as sparse as the input.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            cap: SUBSTITUTION_FILL_CAP,
            max_row_fill: SUBST_MAX_ROW_FILL,
            doubleton_uncapped: false,
            implied_free_per_side: false,
            keep_row: false,
        }
    }
}

impl Default for FillRules {
    fn default() -> Self {
        Self::strict()
    }
}

/// What a configured presolver runs, read by the command line so that `einheit config` prints the
/// shipped value of each presolve setting instead of a second copy of it.
impl DefaultPresolve {
    /// Whether the longer equality substitution (the aggregator) runs.
    pub(crate) fn aggregates(&self) -> bool {
        self.aggregator
    }

    /// The equality substitution's net new-nonzero cap and its per-row fill cap.
    pub(crate) fn fill_caps(&self) -> (isize, usize) {
        (self.fill.cap, self.fill.max_row_fill)
    }

    /// Whether doubleton substitutions are exempt from the matrix-wide fill cap.
    pub(crate) fn exempts_doubletons(&self) -> bool {
        self.fill.doubleton_uncapped
    }

    /// Whether a substitution pivot is admitted as implied free on each side separately.
    pub(crate) fn implied_free_by_side(&self) -> bool {
        self.fill.implied_free_per_side
    }

    /// Whether rows whose dual is provably one-signed are turned into equations.
    pub(crate) fn pins_duals(&self) -> bool {
        self.dual_pin
    }

    /// Whether the dual pin runs on every pass rather than the first.
    pub(crate) fn pins_duals_every_pass(&self) -> bool {
        self.dual_pin_all_passes
    }

    /// How many row sweeps of bound propagation one pass may take: one, or up to
    /// [`PROPAGATION_SWEEP_CAP`] while a sweep closes a box.
    pub(crate) fn propagation_sweeps(&self) -> u32 {
        if self.propagation_fixpoint {
            PROPAGATION_SWEEP_CAP
        } else {
            1
        }
    }
}

impl DefaultPresolve {
    /// The baseline reduction set with the longer aggregator / free-column
    /// equality substitution **enabled** under the **strict** fill rules (opt-in;
    /// default is doubletons only). Byte-identical reduction to the historical
    /// `` seam — the aggregator barely fires under `cap = 0`.
    #[must_use]
    pub fn with_aggregator() -> Self {
        Self {
            aggregator: true,
            fill: FillRules::strict(),
            multi_substitution: false,
            drain_cursor: true,
            aggregator_row_gate: None,
            implied_width_bar: None,
            implied_layer: ImpliedLayer::Off,
            implied_lone_infinite: false,
            revert_multi_sub: false,
            parallel_rows: false,
            dup_cols: false,
            absorb_slack_cols: true,
            propagation_fixpoint: false,
            dominated_cols: false,
            dominated_pairs: false,
            free_singleton: false,
            dup_cols_min_rows: None,
            // the lever is opt-in; every constructor pins it OFF so the carry stays
            // byte-identical and no arm inherits it by construction.
            dual_pin: false,
            dual_pin_all_passes: false,
            integer_tol: None,
        }
    }

    /// The aggregator with an explicit fill discipline. A looser `cap` (common practice is `+10`)
    /// lets the aggregator fold the implied-free columns the strict `cap = 0` rejects, at the cost
    /// of denser LU factors and, on some models, dense rows (ADR 0002 (Pluggable strategies)).
    // The aggregator with an explicit fill discipline — the lever for closing the
    // greenbea reduction-reachability gap (1840 → ~951). A looser `cap` (HiGHS
    // ships `+10`) lets the aggregator fold the implied-free columns the strict
    // `cap = 0` rejects, at the cost of denser LU factors. **Measured against the
    // broad-9 wall before any default flip** — the prize is greenbea reduction
    // *without* re-igniting the `ganges` dense-row pathology (ADR 0002 (Pluggable strategies)).
    #[must_use]
    pub fn with_aggregator_fill(cap: isize, max_row_fill: usize) -> Self {
        Self {
            aggregator: true,
            fill: FillRules {
                cap,
                max_row_fill,
                doubleton_uncapped: false,
                implied_free_per_side: false,
                keep_row: false,
            },
            multi_substitution: false,
            drain_cursor: true,
            aggregator_row_gate: None,
            implied_width_bar: None,
            implied_layer: ImpliedLayer::Off,
            implied_lone_infinite: false,
            revert_multi_sub: false,
            parallel_rows: false,
            dup_cols: false,
            absorb_slack_cols: true,
            propagation_fixpoint: false,
            dominated_cols: false,
            dominated_pairs: false,
            free_singleton: false,
            dup_cols_min_rows: None,
            // the lever is opt-in; every constructor pins it OFF so the carry stays
            // byte-identical and no arm inherits it by construction.
            dual_pin: false,
            dual_pin_all_passes: false,
            integer_tol: None,
        }
    }

    /// Enable or disable the longer aggregator / free-column substitution **without rebuilding the
    /// rest of the configuration** — the builder-style counterpart to
    /// [`with_aggregator`](Self::with_aggregator).
    ///
    /// The constructor form is a *preset*: it also switches `parallel_rows`, `dup_cols` and
    /// `multi_substitution` off, because it predates [`shipped`](Self::shipped). Using it to ask
    /// "what does the aggregator do to the default?" silently runs a different presolve. This
    /// setter is the one to use when amending a configuration you already have.
    // The constructor form is a *preset*: it also switches `parallel_rows`, `dup_cols` and
    // `multi_substitution` off, because it predates [`shipped`](Self::shipped). Reaching for it to
    // answer "what does the aggregator do to the carry?" silently measures a different presolve —
    // on `CMS750_4` that showed up as post-presolve rows going *up*, 14875 → 16377.
    // This setter is the one to use when amending a configuration you already have.
    #[must_use]
    pub fn aggregator(mut self, on: bool) -> Self {
        self.aggregator = on;
        self
    }

    /// Set the equality-substitution fill discipline **on an existing configuration**, leaving
    /// every other rule alone — the builder-style counterpart to
    /// [`with_aggregator_fill`](Self::with_aggregator_fill), and the only way to ask for "the
    /// shipped default, but with a looser cap". Preserves
    /// [`doubleton_uncapped`](FillRules::doubleton_uncapped), which is set separately.
    // Set the equality-substitution fill discipline **on an existing configuration**, leaving every
    // other rule alone — the builder-style counterpart to
    // [`with_aggregator_fill`](Self::with_aggregator_fill), and the only way to ask "the shipped
    // carry, but with a looser cap". Preserves
    // [`doubleton_uncapped`](FillRules::doubleton_uncapped), which is its own lever.
    #[must_use]
    pub fn aggregator_fill(mut self, cap: isize, max_row_fill: usize) -> Self {
        self.aggregator = true;
        self.fill = FillRules {
            cap,
            max_row_fill,
            doubleton_uncapped: self.fill.doubleton_uncapped,
            implied_free_per_side: self.fill.implied_free_per_side,
            keep_row: self.fill.keep_row,
        };
        self
    }

    /// Select the multi-substitution-per-pass fixpoint (see the field docs). Builder-style
    /// so it composes with any constructor: `DefaultPresolve::with_aggregator_fill(5, 20)
    /// .multi_substitution(true)`.
    #[must_use]
    pub fn multi_substitution(mut self, on: bool) -> Self {
        self.multi_substitution = on;
        self
    }

    /// Select the resume-cursor drain (see the field docs). Builder-style so it composes with any
    /// constructor; `false` rescans from row 0.
    // Select the resume-cursor drain (see the field docs). Builder-style so it
    // composes with any constructor; `false` is the pre-rescan carry.
    #[must_use]
    pub fn drain_cursor(mut self, on: bool) -> Self {
        self.drain_cursor = on;
        self
    }

    /// Gate the aggregator per-instance on its achieved incremental row-reduction fraction
    /// (see the [`aggregator_row_gate`](Self::aggregator_row_gate) field docs). Builder-style so it
    /// composes: `DefaultPresolve::with_aggregator_fill(5, 20).multi_substitution(true)
    /// .aggregator_row_gate(Some(0.05))`. A `Some` value is only consulted when the aggregator is on.
    #[must_use]
    pub fn aggregator_row_gate(mut self, threshold: Option<f64>) -> Self {
        self.aggregator_row_gate = threshold;
        self
    }

    /// **implied-bound width bar** (builder). See [`Self::implied_width_bar`]. `None` (default) is
    /// byte-identical to presolve without it.
    // **implied-bound width bar** (builder). See [`Self::implied_width_bar`]. `None`
    // (default) is the byte-identical carry.
    #[must_use]
    pub fn implied_width_bar(mut self, bar: Option<f64>) -> Self {
        self.implied_width_bar = bar;
        self
    }

    /// **revert-path substitution mode** (builder). See [`Self::revert_multi_sub`]. `false`
    /// (default) is byte-identical.
    // **revert-arm substitution mode** (builder). See [`Self::revert_multi_sub`].
    // `false` (default) is the byte-identical carry.
    #[must_use]
    pub fn revert_multi_sub(mut self, on: bool) -> Self {
        self.revert_multi_sub = on;
        self
    }

    /// **parallel-row merge** (builder). See [`Self::parallel_rows`]. `false` (default) is
    /// byte-identical.
    // **parallel-row merge** (builder). See [`Self::parallel_rows`]. `false` (default)
    // is the byte-identical carry.
    #[must_use]
    pub fn parallel_rows(mut self, on: bool) -> Self {
        self.parallel_rows = on;
        self
    }

    /// **zero-cost singleton-column absorption** (builder). `false` by default.
    // **zero-cost singleton-column absorption** (builder). `false` (default) is the carry.
    #[must_use]
    pub fn absorb_slack_cols(mut self, on: bool) -> Self {
        self.absorb_slack_cols = on;
        self
    }

    /// Propagate bounds to a fixpoint within each pass (builder). `false` by default: one sweep.
    /// See the field.
    #[must_use]
    pub fn propagation_fixpoint(mut self, on: bool) -> Self {
        self.propagation_fixpoint = on;
        self
    }

    /// The dominated-column rule (`fix_dominated_columns`, private). Default off; `true` in
    /// [`shipped()`](Self::shipped).
    // The dominated-column rule (`fix_dominated_columns`, private). Default off (the
    // byte-identical carry); `true` in [`shipped()`](Self::shipped).
    #[must_use]
    pub fn dominated_cols(mut self, on: bool) -> Self {
        self.dominated_cols = on;
        self
    }

    /// The pairwise dominated-column rule (`fix_dominated_pairs`, private; the MIP mode only).
    /// Default off, the shipped preset included. See the field.
    #[must_use]
    pub fn dominated_pairs(mut self, on: bool) -> Self {
        self.dominated_pairs = on;
        self
    }

    /// **implied-free column singleton in an inequality row** (`substitute_free_singletons`,
    /// private): a singleton column with a cost whose box the rows imply is substituted out of
    /// its inequality row, which binds at the side the column's reduced cost picks — the field's
    /// free-column substitution on a row whose dual sign is implied. Default off; `shipped()`
    /// carries the measured default.
    #[must_use]
    pub fn free_singleton(mut self, on: bool) -> Self {
        self.free_singleton = on;
        self
    }

    /// **Duplicate-column merge** (builder). See [`Self::dup_cols`]. `false` (default) is
    /// byte-identical.
    // **Duplicate-column merge** (builder). See [`Self::dup_cols`]. `false` (default) is the
    // byte-identical carry.
    #[must_use]
    pub fn dup_cols(mut self, on: bool) -> Self {
        self.dup_cols = on;
        self
    }

    /// **implied column-bound layer** (builder). See [`Self::implied_layer`] and [`ImpliedLayer`].
    /// `Off` (default) is byte-identical.
    // **implied column-bound layer** (builder). See [`Self::implied_layer`] and
    // [`ImpliedLayer`]. `Off` (default) is the byte-identical carry.
    #[must_use]
    pub fn implied_layer(mut self, mode: ImpliedLayer) -> Self {
        self.implied_layer = mode;
        self
    }

    /// **lone-infinite implied bounds** (builder). See the field. Shipped `true`
    /// (ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's)).
    /// Needs the layer on to have any effect.
    // **lone-infinite implied bounds** (builder). See the field. Shipped `true` (ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's));
    // `false` is the pre-flip carry. Needs the layer on to have any effect.
    #[must_use]
    pub fn implied_lone_infinite(mut self, on: bool) -> Self {
        self.implied_lone_infinite = on;
        self
    }

    /// **the dual pin** (builder). See [`Self::dual_pin`] and `convert_dual_pin` (private). `false`
    /// (default) is byte-identical. In the MIP mode the same switch runs the lock pin
    /// (`pin_by_locks`, private): both make a row an equation from an argument about optimal
    /// points.
    // **the dual pin** (builder). See [`Self::dual_pin`] and
    // `convert_dual_pin` (private). `false` (default) is the byte-identical carry. In the MIP mode
    // the same switch runs the lock pin (`pin_by_locks`, private): both make a row an equation
    // from an argument about optimal points.
    #[must_use]
    pub fn dual_pin(mut self, on: bool) -> Self {
        self.dual_pin = on;
        self
    }

    /// **run the pin on every fixpoint pass** (builder). See
    /// [`Self::dual_pin_all_passes`]. `false` (the shipped shape) pins on the first pass only,
    /// where the derivation reads exact model data.
    #[must_use]
    pub fn dual_pin_all_passes(mut self, on: bool) -> Self {
        self.dual_pin_all_passes = on;
        self
    }

    /// **The MIP mode** (builder): reduce so that the integer solutions are preserved, with
    /// `int_tol` the distance from an integer within which a value counts as integral and
    /// `feas_tol` the row violation (scaled by `max(1, |side|)`) within which a point counts as
    /// feasible — the solver's own two tolerances, so the reduction never cuts a point the solver
    /// would accept. The rules are on the `integer_tol` field.
    ///
    /// # Panics
    ///
    /// If `int_tol` is negative, not finite, or `0.5` or more, or `feas_tol` is negative or not
    /// finite.
    #[must_use]
    pub fn mip_mode(mut self, int_tol: f64, feas_tol: f64) -> Self {
        assert!(
            int_tol.is_finite() && (0.0..0.5).contains(&int_tol),
            "an integrality tolerance is finite and in [0, 0.5), not {int_tol}"
        );
        assert!(
            feas_tol.is_finite() && feas_tol >= 0.0,
            "a feasibility tolerance is finite and non-negative, not {feas_tol}"
        );
        self.integer_tol = Some((int_tol, feas_tol));
        self
    }

    /// **Duplicate-column merge size floor** (builder). See [`Self::dup_cols_min_rows`]. `None`
    /// (default) is the compiled `DUP_COLS_MIN_ROWS`; tests pin `Some(0)` to reach the rule on
    /// small fixtures.
    #[must_use]
    pub fn dup_cols_min_rows(mut self, floor: Option<usize>) -> Self {
        self.dup_cols_min_rows = floor;
        self
    }

    /// **doubleton fill exemption** (builder). When on, doubleton substitutions bypass the
    /// matrix-wide net-fill cap on **every** path — including the aggregator gate's strict revert
    /// path, where a low-reduction model actually runs. See [`FillRules::doubleton_uncapped`].
    /// Default off.
    // **doubleton fill exemption** (builder). When on, doubleton substitutions bypass the
    // matrix-wide net-fill cap on **every** path — including the gate's carry-strict REVERT,
    // which is where degen3 (1.1% reduction, under the 0.20 threshold) actually runs. See
    // [`FillRules::doubleton_uncapped`]. Default off (the byte-identical carry).
    #[must_use]
    pub fn doubleton_uncapped(mut self, on: bool) -> Self {
        self.fill.doubleton_uncapped = on;
        self
    }

    /// Per-side implied-free admission for substitution pivots plus the empty-column rule —
    /// [`FillRules::implied_free_per_side`]. Default off; `true` in [`shipped()`](Self::shipped).
    // Per-side implied-free admission for substitution pivots plus the empty-column rule —
    // [`FillRules::implied_free_per_side`]. Default off (the byte-identical carry); `true` in
    // [`shipped()`](Self::shipped).
    #[must_use]
    pub fn implied_free_per_side(mut self, on: bool) -> Self {
        self.fill.implied_free_per_side = on;
        self
    }

    /// Substitution that keeps its row ([`FillRules::keep_row`]); MIP mode only, default off.
    #[must_use]
    pub fn keep_row_substitution(mut self, on: bool) -> Self {
        self.fill.keep_row = on;
        self
    }

    /// **The shipped default presolve config (ADR
    /// ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))).** The
    /// aggressive aggregator (cap 5 / row-fill 20), multi-substitution on, **ungated**
    /// (ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day): its 0.20
    /// keep bar reverted reductions that pay off), and the implied column-bound layer **`Off`**
    /// (its `Admit` mode returned a wrong optimum on some models and was reverted — correctness is
    /// absolute). It is what `solve_with_presolve` and the CLI run by default.
    /// [`default`](Self::default) stays strict for tests; the gate machinery is kept and reachable
    /// via [`aggregator_row_gate`](Self::aggregator_row_gate) (`lp.simplex.presolve.aggregator.keep_share`).
    // **The shipped default presolve config (ADR ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))).** The
    // aggressive aggregator at HiGHS-grade fill (cap 5 / row-fill 20), multi-substitution on,
    // **ungated** (ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day): the keep-gate is retired from the shipped config — its
    // 0.20 bar was reverting reductions that cash to wall, dfl001's −16% among them, while the
    // cells it was built to protect no longer need it under the ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default) carry: gate-off Cruise
    // B/A 0.9802), and the implied column-bound layer **`Off`** (the `Admit` half of
    // ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) returned a wrong optimum on sierra/d2q06c and was reverted the same day —
    // correctness is absolute). It is what `solve_with_presolve` and the CLI run by default.
    // [`default`](Self::default) stays strict for tests; the gate machinery is kept and
    // reachable via [`aggregator_row_gate`](Self::aggregator_row_gate) (`lp.simplex.presolve.aggregator.keep_share`).
    #[must_use]
    pub fn shipped() -> Self {
        // ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's), 2026-09-03. The aggregator's fill discipline is the
        // field's — a net cap of 10 (HiGHS's default substitution fill-in limit) and NO per-row
        // cap (HiGHS keeps none) — with lone-infinite implied bounds in the layer. gen1's 251
        // zero-rhs rows each fold ~39 members into its 1,536-member row: net fill ≤ 0, row fill
        // 39, refused by the previous (5, 20). Tempo ABBA 0.9151: gen1 2.4 s → 0.14 s, gen4
        // 6.3 s → 2.6 s, greenbea 0.90; pilot87 1.23, cycle 1.26, csched007 1.12 are the filed
        // debt. `lp.simplex.presolve.aggregator.fill_cap = 5`, `lp.simplex.presolve.aggregator.row_fill = 20` and
        // `lp.simplex.presolve.implied.lone_infinite = "off"` are the pre-flip carry.
        Self::with_aggregator_fill(10, usize::MAX)
            .implied_lone_infinite(true)
            .multi_substitution(true)
            // no `.aggregator_row_gate(...)` — the aggressive pass is KEPT on every
            // instance. The gate's protective premise (csched007/degen3 pay for small
            // reductions) expired under the doubleton-uncapped carry: both cells now read faster
            // with the gate off (csched007 0.9901, degen3 0.8974, Cruise 8-cycle combo run).
            // ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default) (2026-08-16): parity with HiGHS's doubleton-equation reduction — a doubleton equation is substituted
            // whatever its net fill (row fill is 1 by construction). It is the gate's REVERT arm
            // that this reaches: strict `cap = 0` had refused every doubleton whose pivot column sits
            // in ≥ 4 rows, which was CMS750_4's whole 10× (14875 → 13377 rows, 9691 → 4007 pivots)
            // and traininstance6's 624 → 117. Cruise 0.8641 within-run; the three regressing cells
            // (25fv47 / greenbea / degen3, +6–15% pivots) are our dual's response to a smaller model,
            // filed as (ADR 0046 (the suite decides, not a leg or a cell; the verdict tier is the goal's): reported and filed, not a veto). `lp.simplex.presolve.doubleton_fill_cap = true`
            // is the pre-flip carry.
            .doubleton_uncapped(true)
            // the implied-free test judges each side of the pivot's box on its own, so an
            // implied-free column singleton with a cost — the Andersen & Andersen (1995) rule —
            // is substituted out with its row, and the empty column the substitution can leave
            // behind is fixed. The two-sided carry refused every such candidate because the deps'
            // activity is unbounded on the side that needs nothing: maros-r7's 984 rows and 2803
            // columns (3136 → 2152 rows, the field's reduction), where einheit's dual then takes
            // 0.62 s on the reduced model against 2.47 s on the input.
            // `lp.simplex.presolve.implied.free = "two_sided"` is the pre-flip carry.
            .implied_free_per_side(true)
            // the dominated-column rule (Achterberg et al. 2020 §4.4): a column whose reduced
            // cost cannot change sign over the implied row-dual box is fixed at the bound that
            // sign favours — neos-1582420's node LP loses 7654 columns and, through the singleton
            // rows that leaves, 8041 rows; maros-r7 835 more columns after the per-side
            // substitutions; atrato's 602 unlock its substitutions. `lp.simplex.presolve.dominated_cols =
            // "off"` is the pre-flip carry.
            .dominated_cols(true)
            // the revert arm inherits the multi-substitution drain — the node-leg
            // fixpoint-drip fix (binkar10_1 root 201 passes/120 ms → 2 passes/20 ms; node
            // ladders B/A 0.9556, Sprint control 0.9902 — verified both suites).
            .revert_multi_sub(true)
            // the generalized parallel-row merge (ic97's 523 inequality twins; node
            // ladders B/A 0.9622, ic97 0.8024, Sprint control 0.9979 — verified both suites;
            // deactivates after its first dry pass so no-pair instances pay one scan).
            .parallel_rows(true)
            // ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor): the duplicate-column merge, default ON above the m >= 1200 floor —
            // the column half of duplicate elimination re-raced past its June loss on today's
            // pipeline (the merge's chain rows now cascade: greenbea 141 merges -> -71 rows / -9.2%
            // iterations). ABBA4 Cruise 0.9840 / Sprint 0.9744, no leg measurably worse, June bars
            // (greenbea < 1.028, 80bau3b < 1.132) cleared at 0.917 / 1.008. The floor is
            // load-bearing: unfloored, the candidate scan's O(nnz) fixed cost reads as a real
            // node-leg loss on sub-10 ms solves.
            .dup_cols(true)
            // ADR 0072 (the certified implied-bound layer and the layer-fed dual pin are the shipped presolve default):
            // every admission the layer makes is certified from its source row's live members at
            // the moment of use (ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day)'s
            // un-certified `Admit` had returned sierra at 12.50M against the published 15.39M), a
            // certified-redundant bound is read as absent in a column's dual constraint, and the
            // dual pin gets a second turn after propagation. The three reach the field's second
            // presolve round on atrato (1946 → 987 rows, 4687 → 1286 pivots).
            // `--set lp.simplex.presolve.implied.layer=off --set lp.simplex.presolve.dual_pin=off` is the pre-flip carry.
            .implied_layer(ImpliedLayer::Admit)
            .dual_pin(true)
    }
}

impl Presolver for DefaultPresolve {
    fn presolve(&self, lp: &Model) -> PresolveResult {
        // the profiling accumulators live at THIS boundary — one reset, one report, however
        // many `run_default_impl` invocations the configuration takes (the gate's aggressive →
        // revert pair, the dual-pin infeasibility fallback). A per-run reset+report printed
        // indistinguishable blocks whose keys a last-wins reader conflated across runs.
        #[cfg(feature = "presolve-profile")]
        pprof::reset();
        #[cfg(feature = "presolve-profile")]
        let _wall = std::time::Instant::now();
        let mut result = self.presolve_runs(lp);
        result.reductions.mip_mode = self.integer_tol.is_some();
        #[cfg(feature = "presolve-profile")]
        pprof::report(_wall.elapsed());
        result
    }
}

impl DefaultPresolve {
    /// The dispatch body of [`Presolver::presolve`] — split out so the profiling reset/report can
    /// bracket every `return` path with one pair.
    fn presolve_runs(&self, lp: &Model) -> PresolveResult {
        // Duplicate-column merge, resolved ONCE against the INPUT model's row count: below the
        // floor the rule's prize is measured zero-to-negative while its candidate scan is a
        // fixed O(nnz) tax that sub-10ms solves resolve as a node-leg loss — see
        // [`Self::dup_cols_min_rows`].
        let dup_cols =
            self.dup_cols && lp.num_rows() >= self.dup_cols_min_rows.unwrap_or(DUP_COLS_MIN_ROWS);
        // The MIP mode, resolved once against the input: which columns are integer. Empty when the
        // mode is off OR the model has no integer column, and an empty list is exactly the LP
        // presolve — so a pure LP reduces byte-identically either way. With integer columns
        // present the two rules that argue from LP duality read a row-dual box derived from the
        // continuous columns only (see `Self::integer_tol`).
        let int_cols: Vec<bool> = match self.integer_tol {
            Some(_) if (0..lp.num_cols()).any(|j| lp.is_integer(j)) => {
                (0..lp.num_cols()).map(|j| lp.is_integer(j)).collect()
            }
            _ => Vec::new(),
        };
        let (int_tol, int_feas_tol) = self.integer_tol.unwrap_or((0.0, 0.0));
        let dual_pin = self.dual_pin;
        let dominated_cols = self.dominated_cols;
        // Ungated (the common path, incl. the whole shipped carry): the configured reduction, no
        // second run. The gate only engages when a threshold is set AND the aggregator is on.
        let Some(threshold) = self.aggregator_row_gate.filter(|_| self.aggregator) else {
            return run_default(
                lp,
                self.aggregator,
                self.fill,
                self.multi_substitution,
                self.drain_cursor,
                self.implied_width_bar,
                self.parallel_rows,
                dup_cols,
                self.dominated_pairs,
                self.absorb_slack_cols,
                self.propagation_sweeps(),
                dominated_cols,
                self.free_singleton,
                self.implied_layer,
                self.implied_lone_infinite,
                dual_pin,
                self.dual_pin_all_passes,
                &int_cols,
                int_tol,
                int_feas_tol,
            );
        };

        // gate (single-pass on KEEP). Run the aggressive aggregator ONCE — this IS the winning
        // reduction — then decide KEEP/REVERT from its OWN total row reduction (`rows_before` →
        // aggressive rows). Gating on the aggressive pass alone is deliberate: the theoretically
        // sharper *incremental* discriminator (aggressive-vs-doubleton) needs a SECOND, strict
        // presolve to establish the doubleton baseline, and that pass costs MORE than the win it is
        // meant to protect — on greenbea a full strict presolve (~0.12s) erases its ~14% solve-loop
        // win, netting a wash. Total row reduction ranks IDENTICALLY to the incremental
        // discriminator across the affected Sprint members (greenbea 38% > scfxm2 25% > 25fv47 13% >
        // degen3 2.3% > csched007 1.7% — the same win/loss order it produced beyond doubleton), so a
        // KEEP instance cashes its full win with NO redundant pass, and only the small, cheap-to-
        // presolve losers ever pay a second pass. If presolve *proved* infeasibility, that is an
        // authoritative determination about the LP (a valid reduction cannot make a feasible LP
        // infeasible), so return it directly.
        let aggressive = run_default(
            lp,
            true,
            self.fill,
            self.multi_substitution,
            self.drain_cursor,
            self.implied_width_bar,
            self.parallel_rows,
            dup_cols,
            self.dominated_pairs,
            self.absorb_slack_cols,
            self.propagation_sweeps(),
            dominated_cols,
            self.free_singleton,
            self.implied_layer,
            self.implied_lone_infinite,
            dual_pin,
            self.dual_pin_all_passes,
            &int_cols,
            int_tol,
            int_feas_tol,
        );
        if matches!(aggressive.status, PresolveStatus::Infeasible) {
            return aggressive;
        }
        let rows_before = lp.num_rows();
        let achieved = if rows_before == 0 {
            0.0
        } else {
            rows_before.saturating_sub(aggressive.model.num_rows()) as f64 / rows_before as f64
        };
        if achieved >= threshold {
            return aggressive; // KEEP: one pass, cash the win.
        }

        // REVERT: the aggressive reduction is too small to amortize its solve-loop cost on this
        // instance (csched007/degen3). Fall back to the byte-identical carry-strict result
        // (doubleton-only — `DefaultPresolve::default()` dispatches to exactly this), so a rejected
        // instance takes ZERO risk versus today's carry. A strict-phase infeasibility is likewise
        // authoritative.
        run_default(
            lp,
            false,
            FillRules {
                doubleton_uncapped: self.fill.doubleton_uncapped,
                implied_free_per_side: self.fill.implied_free_per_side,
                ..FillRules::strict()
            },
            // the revert arm's substitution mode. The carry pins it to the
            // single-per-pass `default()` fixpoint; the lever lets it inherit the shipped
            // multi-substitution drain (strict fill rules unchanged) — the node-leg drip's fix.
            self.revert_multi_sub && self.multi_substitution,
            self.drain_cursor,
            self.implied_width_bar,
            self.parallel_rows,
            dup_cols,
            self.dominated_pairs,
            self.absorb_slack_cols,
            self.propagation_sweeps(),
            dominated_cols,
            self.free_singleton,
            self.implied_layer,
            self.implied_lone_infinite,
            // The lever is one global axis: the REVERT arm inherits it too, so an ABBA
            // measures a single configuration rather than a per-arm mixture.
            dual_pin,
            self.dual_pin_all_passes,
            &int_cols,
            int_tol,
            int_feas_tol,
        )
    }
}

/// Column whose box is narrower than this is treated as fixed.
const FIX_TOL: f64 = 1e-9;

/// The most row sweeps bound propagation takes in one pass under
/// [`DefaultPresolve::propagation_fixpoint`]. A guard, not a tuned value: a sweep runs only after
/// one that closed a box, and each column's box closes at most once, so the loop ends on its own. On the multicommodity-flow model where the order dependence was
/// found, every pass stopped within six sweeps.
const PROPAGATION_SWEEP_CAP: u32 = 32;
/// **Primal-feasibility tolerance for presolve's INFEASIBILITY conclusions.**
///
/// Presolve must never be **stricter than the simplex it feeds**. `Options::feasibility_tol` ships
/// at `1e-7` (`simplex/options.rs`), so a point violating a bound by less than that is feasible as
/// far as every downstream stage is concerned, and a box that crosses by less than that is *noise,
/// not a proof*. Judging emptiness at [`FIX_TOL`] made presolve 100× stricter than the engine, so
/// it could reject a model the engine solves to optimality.
///
/// The bug this fixes: a depth-10 node LP of `neos-4387871-tavua` carries a **bound of
/// `12.999999987`** on an equality row whose sides are exactly `13` — node bounds descend from a
/// fractional LP solution, so the *data itself* carries ~1e-8 slop, far above anything float
/// accumulation would produce. Bound propagation therefore derived a lower bound of `+1.3e-8` for a
/// column branched to an upper bound of `0`, the box "crossed" by `1.3e-8`, and presolve reported
/// `Infeasible` **with zero simplex iterations** — on a model the presolve-off path solves to
/// `14.450816620835`. In branch and bound a false infeasible **prunes a subtree that may contain
/// the optimum**: not a slow answer, a wrong one. When Einheit claims optimal, it must be optimal.
///
/// Only *conclusions* move to this tolerance. Reduction strength is untouched: what counts as a
/// tightening, or as fixed, still uses [`FIX_TOL`], so every model that presolved successfully
/// before presolves identically. Only models that previously exited `Infeasible` can change.
// The bug this fixes, from the first presolve-on Marathon standing:
// a depth-10 node LP of `neos-4387871-tavua` carries a **bound of `12.999999987`** on an equality
// row whose sides are exactly `13` — node bounds descend from a fractional LP solution, so the
// *data itself* carries ~1e-8 slop, far above anything float accumulation would produce. Bound
// propagation therefore derived a lower bound of `+1.3e-8` for a column branched to an upper bound
// of `0`, the box "crossed" by `1.3e-8`, and presolve reported `Infeasible` **with zero simplex
// iterations** — on a model HiGHS and our own presolve-OFF path both solve to `14.450816620835`.
// In branch and bound a false infeasible **prunes a subtree that may contain the optimum**: not a
// slow answer, a wrong one. When Einheit claims optimal, it must be optimal.
const PRIMAL_FEAS_TOL: f64 = 1e-7;
/// Row with |hi − lo| <= this is treated as an equality.
const EQ_TOL: f64 = 1e-10;
/// Minimum |coeff| to use as a substitution pivot.
const PIVOT_TOL: f64 = 1e-10;
/// Absolute floor below which a folded coefficient is dropped. On its own this is not a
/// cancellation test at all — see [`ERR_ZERO_FACTOR`], the running error bound that is.
const FILL_TOL: f64 = 1e-14;
/// **Every quantity presolve computes carries a running error bound, and every zero-test is taken
/// against it.**
///
/// A coefficient a substitution builds by summing `K` terms of magnitude up to `M` carries
/// round-off of order `K·u·M`, so an exact cancellation does not surface as `0`: it surfaces as a
/// residual that is tiny relative to `M` and arbitrarily large in absolute terms — and a
/// substitution then *transports* that residual, multiplied by `c/a_p`, into rows whose own
/// magnitudes say nothing about it. Mészáros `iprob` shows both: 3000 doubleton equations
/// `aᵢ·x₁ + xᵢ = 1` over free columns fold into one dense row whose hub coefficient cancels
/// **exactly** in the model's decimal data (`Σ wᵢaᵢ = 0`) and reads `~1e-10` in `f64` after terms
/// of order `1e5` were summed — four orders above [`FILL_TOL`]; under the rescan drain the
/// aggregator substitutes *through* that row once it has shrunk to 22 entries, and five pivots
/// later the last row reads `2.5e-9·x = 3.2e7` with every one of its own coefficients of order
/// `1`. Either way the singleton-row fold divided the right-hand side by round-off, fixed the hub at
/// `1e13`–`1e16`, and an infeasible model came back `Optimal` in zero simplex iterations. A floor
/// relative to the row's own scale catches the first and is structurally blind to the second.
///
/// So the working form keeps, beside every coefficient ([`Working::row_err`]) and every right-hand
/// side ([`Working::rhs_err`]), a first-order **running bound on its absolute error**, in the
/// classical form: an input datum starts at `u·|a|` (its decimal→binary conversion), a product or
/// quotient adds `u·|result|` plus the operands' bounds scaled by the partner, a sum adds `u·|sum|`
/// plus both operands' bounds. Every test presolve makes of the form "is this computed value zero?"
/// — a folded coefficient, a fresh fill, a singleton row's coefficient, an empty row's right-hand
/// side — reads `|value| ≤ ERR_ZERO_FACTOR × bound`: a value inside its own error bound is
/// indistinguishable from zero and is treated as zero. The bound is `u = 2⁻⁵³` per operation, so on
/// a healthy fold it sits at `~1e-15` relative and nothing an absolute drop would keep is touched;
/// it grows only where cancellation or transport actually happened. A plain absolute `1e-9` drop on
/// a summed coefficient catches some cancellation residuals and not others.
///
/// `ERR_ZERO_FACTOR = 2` covers the first-order model's omissions (second-order terms, FMA
/// contraction); measured (`EINHEIT_PRESOLVE_TRACE` under `presolve-profile`), the dropped
/// residuals sit at `0.7%`–`4%` of their bounds, and on most models the bound drops nothing at all.
/// [`FILL_TOL`] stays as the absolute floor beneath it.
// `ERR_ZERO_FACTOR = 2` covers the first-order model's omissions (second-order terms, FMA
// contraction); measured (`EINHEIT_PRESOLVE_TRACE` under `presolve-profile`), the dropped
// residuals sit at `0.7%`–`4%` of their bounds — iprob `6.9e-3` under both drains, the gate's
// synthetic chain `4.3e-2` — and on every ladder-pool instance the bound drops nothing at all.
// [`FILL_TOL`] stays as the absolute floor beneath it.
// So the working form keeps, beside every coefficient ([`Working::row_err`]) and every right-hand
// side ([`Working::rhs_err`]), a first-order **running bound on its absolute error**, in the
// classical form: an input datum starts at `u·|a|` (its decimal→binary conversion), a product or
// quotient adds `u·|result|` plus the operands' bounds scaled by the partner, a sum adds `u·|sum|`
// plus both operands' bounds. Every test presolve makes of the form "is this computed value zero?"
// — a folded coefficient, a fresh fill, a singleton row's coefficient, an empty row's right-hand
// side — reads `|value| ≤ ERR_ZERO_FACTOR × bound`: a value inside its own error bound is
// indistinguishable from zero and is treated as zero. The bound is `u = 2⁻⁵³` per operation, so on
// a healthy fold it sits at `~1e-15` relative and nothing the carry kept is touched; it grows only
// where cancellation or transport actually happened. HiGHS applies an absolute `1e-9` drop to a
// summed coefficient; that catches iprob's default-drain residual and not its rescan one.
const ERR_ZERO_FACTOR: f64 = 2.0;
/// Unit round-off of `f64`, `2⁻⁵³` — the per-operation increment of the running error bound.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;
/// Dual-feasibility tolerance for the implied row-dual layer — the same value HiGHS holds its
/// own dual-feasibility tolerance to. Every sign test in [`convert_dual_pin`] is taken against
/// it, full-form the same way HiGHS applies its own; the layer decides whether a row is an **equation**,
/// so a sloppy tolerance here is a wrong answer, not a slow one.
const DUAL_FEAS_TOL: f64 = 1e-7;
// **HiGHS's `1000×` margin on this tolerance is DELIBERATELY NOT ADOPTED**, which
// is a divergence from taking HiGHS's tolerance discipline whole and so carries its argument here.
//
// That margin exists in HiGHS because its implied bounds **feed back** into further derivations, so
// a chain of micro-tightenings really can walk a value across a threshold. Ours cannot: the
// activity sums read the row-type box and never the derived bounds, and the update is a single
// monotone max/min per side. So the margin damps a chain that does not exist here, and it costs two
// things measured on our own instances — a strictly stronger witness gets rejected for not beating
// the incumbent by `1e-4` even when it would cross the `1e-7` pin threshold, and, because the
// update is then **not idempotent under reordering**, the recorded bound becomes a function of
// COLUMN ORDER (two files differing only by a column swap pinned 0 rows and 1 row).
//
// Dropping it makes the update a pure monotone max/min, hence **order-invariant**: the derived
// bounds are a function of the model alone. Verified with the margin removed — 80bau3b register
// unchanged (74 pinned, delta 9, identical objective), the column-order pair now agreeing, the gate
// 10/10, and 40 000 differential trials clean.
/// The negligible-magnitude floor, matching the value HiGHS uses. A derived row-dual bound `b`
/// with `|b| * DUAL_BOUND_TINY > DUAL_FEAS_TOL` is discarded as numerically meaningless — a huge
/// bound is round-off, not information, and it is exactly the shape that would fake a strict sign.
const DUAL_BOUND_TINY: f64 = 1e-14;
/// Maximum *net* new nonzeros an equality substitution may add before it is skipped. A substitution
/// that densifies the reduced matrix can make the smaller LP slower to factorize and solve, so we
/// only substitute when it is fill-neutral-ish. `0` admits the eliminated equality row's reclaim
/// plus one net new entry — the common doubleton case where `dep_j` is fresh in exactly one of the
/// pivot column's rows. The same cap gates the general **aggregator / free-column** substitution
/// (the eliminated column appears in more than one row and/or the equality row has more than two
/// nonzeros): we count the *exact* net new nonzeros the fold would create and skip it past the cap,
/// because equality substitution fills the LU factors (the dominant per-pivot cost).
// Maximum *net* new nonzeros an equality substitution may add before it is skipped. A substitution
// that densifies the reduced matrix can make the smaller LP slower to factorize and solve, so we
// only substitute when it is fill-neutral-ish. `0` admits the eliminated equality row's reclaim
// plus one net new entry — the common doubleton case where `dep_j` is fresh in exactly one of the
// pivot column's rows. The same cap gates the general **aggregator / free-column** substitution
// (the eliminated column appears in more than one row and/or the equality row has more than two
// nonzeros): we count the *exact* net new nonzeros the fold would create and skip it past the cap,
// because reduction count ≠ wall win — equality substitution fills the LU factors (the dominant
// per-pivot cost), which is why presolve regressed `ganges` before this guard.
const SUBSTITUTION_FILL_CAP: isize = 0;
/// Threshold-Markowitz stability factor for the single-row eliminations — a free column singleton
/// or an equation singleton substituted out through its one row. A pivot's `|coeff|` must be at
/// least this fraction of the row's largest `|coeff|`, so we never pivot on a near-cancelling small
/// entry (mirrors the sparse-LU `threshold Markowitz` knob — ties sparsity against stability).
/// Pivoting on a tiny coefficient amplifies round-off in every folded coefficient `b_k/a_p`.
const SUBST_PIVOT_STABILITY: f64 = 0.1;
/// The stability bar of an **equality substitution**'s pivot: its `|coeff|` must be at least this
/// fraction of the largest `|coeff|` on its **row** or on its **column** ([`column_admits_pivot`]),
/// so it is never small on both lines. A pivot small in its row scales the folded coefficients
/// `b_k/a_p` up, one small in its column the multipliers `c_r/a_p`; the substitution's growth is
/// their product, and either line clearing the bar bounds it by the other's. `0.01` on either
/// line is the rule and the default HiGHS's presolve applies to the same substitutions — the
/// field's value, the way [`FillRules`] takes its fill cap, not one fitted here. A row-only bar of
/// [`SUBST_PIVOT_STABILITY`] refused the free-column pivots of staircase equations whose column
/// holds no larger entry (the Mészáros `misc` water models, where it left 13–20 % more rows than
/// the field).
const SUBST_PIVOT_THRESHOLD: f64 = 0.01;
/// Maximum number of *new* nonzeros an equality substitution may add to **any single** row. The net
/// matrix-fill cap ([`SUBSTITUTION_FILL_CAP`]) bounds total nonzeros, but a substitution can be
/// net-sparsifying while making *one* row dense: a short equality row whose pivot lives in just one
/// other row dumps all `L−1` deps there. A single dense row/column wrecks sparse-LU fill — the
/// dominant per-pivot cost — even though the matrix shrank (measured: `ganges` regressed 1.7×→2.6×
/// wall on row-fill alone, with iterations *and* matrix nnz both down). Capping per-row fill keeps
/// the factorization sparse; `1` admits the fill-neutral doubleton and short aggregator rows whose
/// deps mostly already overlap the touched row, and rejects the dense-row pathology.
const SUBST_MAX_ROW_FILL: usize = 1;

/// Working scratch form. Presolve edits this in place, then emits a clean CSC [`Model`].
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
    /// Rows whose [`Working::row_singleton`] entry may be stale — every structural
    /// mutation records the rows it touched here, and [`Working::refresh_singletons`] recomputes
    /// exactly those instead of walking all `m` rows.
    ///
    /// The cache is read in **one** place (the singleton-row fold at the top of each fixpoint
    /// pass), but a full recompute after each accepted substitution and each removed column would
    /// cost `O(substitutions × m)` to maintain information that changes in `O(1)` places per
    /// reduction.
    ///
    /// Duplicates are allowed and harmless (a recompute is idempotent); the list is drained, not
    /// reallocated. The invariant this must uphold is *exactly* that of a full recompute: after
    /// `refresh_singletons`, `row_singleton` equals what a full recompute would produce at that
    /// moment — deliberately including the staleness a full recompute leaves after a pass that ends
    /// without a refresh, so no reduction decision moves. `Working::assert_singletons_exact` checks
    /// it against a full recompute on every refresh in a debug build, which is what makes a missed
    /// mutation site a test failure rather than a silent divergence.
    // The cache is read in **one** place (the singleton-row fold at the top of each fixpoint
    // pass), but it is refreshed once per accepted substitution and once per removed column, so
    // the carry paid `O(substitutions × m)` — **74.9 million row tests on traininstance6**, 66% of
    // timed presolve, to maintain information that changes in `O(1)` places per reduction.
    //
    // Duplicates are allowed and harmless (a recompute is idempotent); the list is drained, not
    // reallocated. The invariant this must uphold is *exactly* the carry's: after
    // `refresh_singletons`, `row_singleton` equals what a full recompute would produce at that
    // moment — deliberately including the staleness the carry itself carries out of a pass that
    // ends without a refresh, so no reduction decision moves. `Working::assert_singletons_exact`
    // checks it against a full recompute on every refresh in a debug build, which is what makes a
    // missed mutation site a test failure rather than a silent divergence.
    singleton_dirty: Vec<usize>,
    /// CSR-style row adjacency: `row_entries[i]` = live `(col, coeff)` for row i.
    /// Maintained in sync with `cols` to avoid O(n*m) column scans.
    row_entries: Vec<Vec<(usize, f64)>>,
    /// **Running absolute-error bound of every coefficient**, position-aligned with
    /// [`Working::row_entries`] (`row_err[i][p]` bounds `row_entries[i][p].1`). Every mutation of
    /// a row's entry list mirrors into it — [`Working::remove_row_col`] is the one removal path —
    /// and the fold propagates it through each product and sum ([`ERR_ZERO_FACTOR`]). Only rows
    /// are annotated: the column store's values are the same numbers, and every zero-test reads
    /// the row side.
    row_err: Vec<Vec<f64>>,
    /// Running absolute-error bound of row `i`'s right-hand side (one bound for both sides — they
    /// shift by the same constants). Read by the empty-row test.
    rhs_err: Vec<f64>,
    /// Running absolute-error bound of column `j`'s cost, propagated through every transfer of a
    /// substituted column's cost onto the columns it is replaced by ([`Working::transfer_cost`]).
    /// Read by the empty-column rule's sign test and the dominated-column rule's reduced cost.
    obj_err: Vec<f64>,
    /// Substitution pivots the per-side implied-free test admitted that the two-sided test would
    /// have refused ([`FillRules::implied_free_per_side`]), surfaced as
    /// [`PresolveStats::per_side_pivots`]. A `Cell` because the test runs under a shared borrow of
    /// the working form. `0` whenever the option is off.
    // Substitution pivots the per-side implied-free test admitted that the two-sided carry
    // would have refused ([`FillRules::implied_free_per_side`]) — the lever's non-vacuity
    // observable, surfaced as [`PresolveStats::per_side_pivots`]. A `Cell` because the test
    // runs under a shared borrow of the working form. `0` whenever the lever is off.
    per_side_pivots: Cell<u32>,
    /// Accumulated objective offset from fixed and substituted columns.
    obj_offset: f64,
    /// **implied-bound layer.** When `true`, propagation-derived column bounds are kept BESIDE the
    /// model's own bounds instead of being materialized into them. `false` leaves the four arrays
    /// below empty and every path byte-identical to presolve without the layer.
    // **implied-bound layer.** When `true`, propagation-derived column bounds are kept
    // BESIDE the model's own bounds (the same layered structure HiGHS keeps) instead of being
    // materialized into them. `false` leaves the four arrays below empty and every path
    // byte-identical to the carry.
    impl_layer: bool,
    /// `Full` only: keep a derived bound OUT of the model when it would turn an infinite side
    /// finite. `Admit` leaves this false and seats exactly as the default does, so the emitted box
    /// geometry is unchanged and only the predicate's reach moves.
    // `Full` only: keep a derived bound OUT of the model when it would turn an infinite side
    // finite. `Admit` leaves this false and seats exactly as the carry does, so the emitted box
    // geometry is unchanged and only the predicate's reach moves.
    impl_shield: bool,
    /// Lone-infinite implied bounds recorded in the layer (`DefaultPresolve::implied_lone_infinite`).
    impl_lone_inf: bool,
    /// Propagation-derived lower/upper bound per column (`±inf` = none derived). Only the
    /// **layer** carries a bound whose model side was infinite; a bound tightening an
    /// already-finite side is still materialized (it cannot change a column's boxed-ness) and
    /// recorded here too, so the implied-free predicate sees one uniform array.
    impl_col_lower: Vec<f64>,
    impl_col_upper: Vec<f64>,
    /// The live row each side's implied bound was derived from (`usize::MAX` = none). An implied
    /// bound is a consequence of its source row: once that row dies the bound is reset, so the
    /// layer only ever holds consequences of the **live** system.
    impl_src_lower: Vec<usize>,
    impl_src_upper: Vec<usize>,
    /// Reverse index row → columns that recorded a bound sourced from it. Entries may be stale
    /// (a later row re-sourced the column); the `impl_src_*` equality check filters them.
    row_impl_cols: Vec<Vec<usize>>,
    /// **net-fill scan scratch.** Two stamp arrays (length `n`) that turn the exact fill
    /// scan's membership test from a linear row walk per *(row, dep)* pair into an `O(1)` lookup.
    /// `RefCell` because `choose_substitution_pivot` takes `&Working` — the same interior-mutability
    /// idiom the factorization scratch uses. Stamped by a monotone generation so neither array is
    /// ever cleared; retained across passes, so the hot path allocates nothing.
    fill_scan: RefCell<FillScanScratch>,
    /// **Row/bound generation** for the certificate cache: bumped by every row mutation
    /// (`dirty_row`) and every column-bound write, so a cached row activity is exactly as fresh
    /// as the model it was read from.
    act_gen: Cell<u64>,
    /// **Row-type generation** — bumped by anything that can change a column's count of infinite
    /// dual-row contributions: a row dropped, a row bound crossing between finite and infinite,
    /// or a column leaving the model.
    ///
    /// Deliberately NOT [`Self::act_gen`]. That one moves on every accepted *bound tightening*,
    /// which happens constantly and would invalidate this cache on every pass; the dual box reads
    /// only the row TYPE (`y_lo ∈ {0, −∞}`, `y_hi ∈ {0, +∞}`), and bound propagation never writes
    /// a row bound — every occurrence in `propagate_bounds` is a read. So the two generations
    /// answer different questions and the coarser one is the wrong key here.
    row_type_gen: Cell<u64>,
    /// Per-row activity over the members' MODEL boxes, tagged with the generation it was built
    /// at (`row_activity_model`). The certificate's O(1) read: a row is summed at most once per
    /// generation, whatever the number of columns that certify from it.
    row_act_cache: RefCell<Vec<(u64, RowActivity)>>,
    /// The MIP mode's integer columns, by input column: empty when the mode is off or the model
    /// has none, which is the LP presolve exactly (`DefaultPresolve::integer_tol`).
    int_col: Vec<bool>,
    /// The MIP mode's integrality tolerance; unread when [`Self::int_col`] is empty.
    int_tol: f64,
    /// The MIP mode's feasibility tolerance, which widens a derived integer bound before it is
    /// rounded (`DefaultPresolve::integer_tol`); unread when [`Self::int_col`] is empty.
    int_feas_tol: f64,
}

/// scratch for the exact net-fill scan. `dep_stamp[col] == dep_gen` marks a dependency of the
/// candidate under test; `seen_stamp[col] == row_gen` marks one already counted in the row under
/// test, which makes the hit count robust to a duplicated column in a row's entry list rather than
/// relying on it not occurring.
#[derive(Debug, Default)]
struct FillScanScratch {
    dep_stamp: Vec<u32>,
    seen_stamp: Vec<u32>,
    dep_gen: u32,
    row_gen: u32,
}

/// presolve-phase profiling (feature `presolve-profile`): thread-local per-phase wall
/// accumulators, reset at [`Presolver::presolve`] entry and printed ONCE at its exit — never per
/// `run_default_impl` call. One `presolve()` can span several runs (the gate's aggressive →
/// revert pair, the dual-pin infeasibility fallback), and a per-run reset+report printed
/// indistinguishable blocks whose keys a last-wins reader conflated across runs — eil33-2's
/// `e2-choose 65.9ms` beside `e-substitute 0.0ms`. Presolve runs off the simplex hot
/// path, so the timer overhead is negligible; still fully gated so the default release build
/// compiles it out. Used to size WHERE the aggregator candidate-search pass spends its time.
/// **The known-point probe** (feature `presolve-profile`, env `EINHEIT_PRESOLVE_XSTAR=<file>`): a
/// point known to be feasible for the ORIGINAL model — one value per original column, in order
/// (e.g. HiGHS's optimum) — checked against the working model after every rule of every pass, and
/// against every column fixing. A primal reduction must keep the point's projection feasible, so
/// the first line printed names the rule that manufactured an infeasibility; this is how
/// (pilot87, propagation cancellation) was localized in one run. Fully gated: the release build
/// compiles it out.
#[cfg(feature = "presolve-profile")]
mod xstar_probe {
    use super::Working;
    use std::cell::RefCell;
    thread_local! {
        static XS: RefCell<Option<Option<Vec<f64>>>> = const { RefCell::new(None) };
    }
    fn with_point<R>(f: impl FnOnce(&[f64]) -> R) -> Option<R> {
        XS.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                *slot = Some(std::env::var_os("EINHEIT_PRESOLVE_XSTAR").map(|path| {
                    std::fs::read_to_string(&path)
                        .expect("EINHEIT_PRESOLVE_XSTAR must name a readable file")
                        .lines()
                        .filter_map(|l| l.trim().parse::<f64>().ok())
                        .collect()
                }));
            }
            slot.as_ref().unwrap().as_deref().map(f)
        })
    }
    /// Live boxes and live rows against the point's projection.
    pub(super) fn check(w: &Working, label: &str) {
        with_point(|x| {
            if x.len() != w.cols.len() {
                return;
            }
            let mut bad = 0usize;
            for j in 0..w.cols.len() {
                if w.cols[j].is_none() {
                    continue;
                }
                let v = x[j];
                let tol = 1e-6 * (1.0 + v.abs());
                if v < w.col_lower[j] - tol || v > w.col_upper[j] + tol {
                    if bad < 5 {
                        eprintln!(
                            "xstar[{label}] COL j={j} x*={v:.10} box=[{:.10},{:.10}]",
                            w.col_lower[j], w.col_upper[j]
                        );
                    }
                    bad += 1;
                }
            }
            for i in 0..w.row_alive.len() {
                if !w.row_alive[i] {
                    continue;
                }
                let mut act = 0.0;
                for &(j, a) in &w.row_entries[i] {
                    if w.cols[j].is_some() {
                        act += a * x[j];
                    }
                }
                let tol = 1e-6 * (1.0 + act.abs());
                if act < w.row_lower[i] - tol || act > w.row_upper[i] + tol {
                    if bad < 5 {
                        eprintln!(
                            "xstar[{label}] ROW i={i} act={act:.10} box=[{:.10},{:.10}]",
                            w.row_lower[i], w.row_upper[i]
                        );
                    }
                    bad += 1;
                }
            }
            if bad > 0 {
                eprintln!("xstar[{label}] {bad} violations");
            }
        });
    }
    /// A column about to be removed at `value` — a primal fixing must agree with the point.
    pub(super) fn check_fixed(j: usize, value: f64, label: &str) {
        with_point(|x| {
            if let Some(&v) = x.get(j) {
                if (v - value).abs() > 1e-6 * (1.0 + v.abs()) {
                    eprintln!("xstar[{label}] FIX j={j} at {value:.10} but x*={v:.10}");
                }
            }
        });
    }
}

#[cfg(feature = "presolve-profile")]
mod pprof {
    use std::cell::{Cell, RefCell};
    use std::time::Duration;
    thread_local! {
        static ACC: RefCell<Vec<(&'static str, u128)>> = const { RefCell::new(Vec::new()) };
        static PASSES: Cell<u64> = const { Cell::new(0) };
        /// trace: which `run_default_impl` call within the current `presolve()` a
        /// substitution belongs to (the gate runs aggressive then strict on a REVERT).
        /// Reset with the rest at the `presolve()` boundary, bumped per run.
        static RUNS: Cell<u64> = const { Cell::new(0) };
    }
    pub(super) fn add(key: &'static str, d: Duration) {
        let ns = d.as_nanos();
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            match a.iter_mut().find(|(k, _)| *k == key) {
                Some(e) => e.1 += ns,
                None => a.push((key, ns)),
            }
        });
    }
    pub(super) fn bump_pass() {
        PASSES.with(|p| p.set(p.get() + 1));
    }

    thread_local! {
        /// Per row: the fingerprint at the last visit that found NO admissible pivot. `None` once
        /// the row yields one — a row that substituted is a different row next time.
        static MEMO_FP: RefCell<Vec<Option<u64>>> = const { RefCell::new(Vec::new()) };
    }

    /// Everything `pivot_is_implied_free_rowlocal` reads for row `i`, hashed. Deliberately the
    /// *state*, not a maintained stamp: a fingerprint cannot miss a mutation site.
    pub(super) fn row_memo_fingerprint(
        w: &super::Working,
        i: usize,
        entries: &[(usize, f64)],
    ) -> u64 {
        /// FNV-1a, one 64-bit word at a time. A free function rather than a closure over `h`:
        /// a closure would hold `h` borrowed for the whole build and the hash could not be read
        /// back at the end.
        #[inline]
        fn mix(h: u64, x: u64) -> u64 {
            (h ^ x).wrapping_mul(0x0000_0100_0000_01b3)
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h = mix(h, entries.len() as u64);
        h = mix(h, w.row_lower[i].to_bits());
        h = mix(h, w.row_upper[i].to_bits());
        for &(j, a) in entries {
            h = mix(h, j as u64);
            h = mix(h, a.to_bits());
            h = mix(h, w.col_lower[j].to_bits());
            h = mix(h, w.col_upper[j].to_bits());
        }
        h
    }

    fn with_memo<R>(f: impl FnOnce(&mut Vec<Option<u64>>) -> R) -> R {
        MEMO_FP.with(|m| f(&mut m.borrow_mut()))
    }

    /// One equality-row visit. Counts a HIT when this row was last found pivot-less at the same
    /// fingerprint — i.e. the candidate walk about to run is repeating a decided answer.
    pub(super) fn memo_visit(i: usize, fp: u64, n_cands: usize) {
        let hit = with_memo(|m| {
            if m.len() <= i {
                m.resize(i + 1, None);
            }
            m[i] == Some(fp)
        });
        counts(|c| {
            c.memo_visits += 1;
            c.memo_visit_cands += n_cands as u64;
            if hit {
                c.memo_hits += 1;
                c.memo_hit_cands += n_cands as u64;
            }
        });
    }

    thread_local! {
        /// Set by [`note_row_consulted_layer`] whenever a candidate of the row currently being
        /// walked consulted `layer_side_certified`; read and cleared by [`memo_dry`]. A row that
        /// consulted the certificate cannot be memoed on a row-local key, because the certificate
        /// reads another row.
        static ROW_TOUCHED_LAYER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// A candidate of the row being walked consulted the layer certificate.
    pub(super) fn note_row_consulted_layer() {
        ROW_TOUCHED_LAYER.with(|f| f.set(true));
    }

    /// Clear the per-row layer flag — called before each equality row's candidate walk.
    pub(super) fn row_layer_flag_reset() {
        ROW_TOUCHED_LAYER.with(|f| f.set(false));
    }

    /// The row admitted no pivot at this fingerprint.
    pub(super) fn memo_dry(i: usize, fp: u64) {
        // Split the dry rows by whether a sound row-local memo could record them.
        let touched = ROW_TOUCHED_LAYER.with(|f| f.replace(false));
        counts(|c| {
            if touched {
                c.lf_rows_blocked += 1;
            } else {
                c.lf_rows_memoable += 1;
            }
        });
        memo_dry_inner(i, fp);
    }

    fn memo_dry_inner(i: usize, fp: u64) {
        with_memo(|m| {
            if m.len() <= i {
                m.resize(i + 1, None);
            }
            m[i] = Some(fp);
        });
    }

    /// The row yielded a pivot — whatever it was, it is not that row any more.
    pub(super) fn memo_clear(i: usize) {
        with_memo(|m| {
            if m.len() <= i {
                m.resize(i + 1, None);
            }
            m[i] = None;
        });
    }
    /// One `run_default_impl` invocation started. Accumulators are NOT touched — they span the
    /// whole `presolve()` call; only the run index for the trace advances.
    pub(super) fn bump_run() {
        RUNS.with(|r| r.set(r.get() + 1));
    }

    /// one line per accepted substitution on stderr when `EINHEIT_PRESOLVE_TRACE` is set —
    /// `presolve.subst row=<i> elim=<j> a=<pivot> deps=<j:coeff,...> len=<L> net_fill=<n>
    /// pass=<p> run=<r>`. Indices are the working copy's, i.e. the input model's row/column order.
    pub(super) fn trace_substitution(
        row: usize,
        elim_j: usize,
        elim_a: f64,
        deps: &[(usize, f64)],
        len: usize,
        net_fill: isize,
    ) {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("EINHEIT_PRESOLVE_TRACE").is_some()) {
            return;
        }
        let deps_s: Vec<String> = deps.iter().map(|(j, c)| format!("{j}:{c:.6e}")).collect();
        eprintln!(
            "presolve.subst row={row} elim={elim_j} a={elim_a:.6e} deps={} len={len} net_fill={net_fill} pass={} run={}",
            deps_s.join(","),
            PASSES.with(|p| p.get()),
            RUNS.with(|r| r.get())
        );
    }
    /// one line per value the running error bound read as zero, on stderr when
    /// `EINHEIT_PRESOLVE_TRACE` is set — `presolve.zero kind=<cancel|fill|singleton|rhs> row=<i>
    /// col=<j> value=<v> bound=<e> ratio=<|v|/e>`. The ratio is the evidence behind
    /// `ERR_ZERO_FACTOR`: how far inside its own bound each dropped residual sat.
    pub(super) fn trace_zero(kind: &str, row: usize, col: usize, value: f64, bound: f64) {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("EINHEIT_PRESOLVE_TRACE").is_some()) {
            return;
        }
        eprintln!(
            "presolve.zero kind={kind} row={row} col={col} value={value:.6e} bound={bound:.6e} ratio={:.3e} pass={} run={}",
            value.abs() / bound,
            PASSES.with(|p| p.get()),
            RUNS.with(|r| r.get())
        );
    }
    pub(super) fn reset() {
        ACC.with(|a| a.borrow_mut().clear());
        PASSES.with(|p| p.set(0));
        RUNS.with(|r| r.set(0));
        COUNTS.with(|c| *c.borrow_mut() = Counts::default());
        MEMO_FP.with(|m| m.borrow_mut().clear());
    }

    /// work counters for the substitution pass. Timers alone cannot separate "the pass is
    /// intrinsically expensive" from "the pass repeats work" — only a count of the units of work
    /// actually executed can, and a count is also immune to the timer distortion a per-candidate
    /// `Instant` read would introduce. Every field is a plain `u64` accumulated from a LOCAL in the
    /// hot loop and folded in once per call, so the innermost loops carry no `RefCell` traffic.
    #[derive(Debug, Default, Clone, Copy)]
    pub(super) struct Counts {
        /// Rows visited by the `start..m` scan in `reduce_one_substitution`.
        pub rows_scanned: u64,
        /// Rows that passed liveness / nnz / equality eligibility (a pivot choice was attempted).
        pub eq_rows: u64,
        /// Candidate columns entering the stability test.
        pub cands: u64,
        /// Candidates that reached the exact net-fill scan (stability + implied-free passed).
        pub cands_scanned: u64,
        /// Rows walked by the exact net-fill scan, summed over candidates.
        pub fillscan_rows: u64,
        /// Row nonzeros touched by the exact net-fill scan, summed — the scan's real size.
        pub fillscan_nnz: u64,
        /// Substitutions accepted.
        pub accepted: u64,
        /// `refresh_singletons` calls made from the substitution pass.
        pub refresh_calls: u64,
        /// Rows walked by those refreshes, summed.
        pub refresh_rows: u64,
        /// Candidates rejected by the threshold-Markowitz stability floor.
        pub rej_stability: u64,
        /// Candidates rejected by the implied-free admission test.
        pub rej_implfree: u64,
        /// Calls into the row-local implied-free re-derivation.
        pub rowlocal_calls: u64,
        /// Row entries walked by that re-derivation, summed — its real size.
        pub rowlocal_nnz: u64,
        /// Row-local rejections whose cause was a non-finite dep activity (an unbounded dep),
        /// decidable without summing anything.
        pub rowlocal_rej_inf: u64,
        /// Memo census: equality-row visits, and how many were repeating a decided answer.
        pub memo_visits: u64,
        pub memo_hits: u64,
        /// Candidate evaluations those visits carried, total and on the hits — the work a memo
        /// would remove.
        pub memo_visit_cands: u64,
        pub memo_hit_cands: u64,
        /// Folded coefficients the running error bound ([`super::ERR_ZERO_FACTOR`]) dropped that
        /// the absolute [`super::FILL_TOL`] alone would have kept. Zero on an instance means its
        /// presolve is byte-identical to one with the absolute drop alone.
        // Folded coefficients the running error bound ([`super::ERR_ZERO_FACTOR`]) dropped that
        // the absolute [`super::FILL_TOL`] alone would have kept — the fold's differential
        // against the carry. Zero on an instance means its presolve is byte-identical to the
        // carry's.
        pub err_cancel_drops: u64,
        /// Fresh fill entries the bound declined to write (same differential, the insertion side).
        pub err_fill_skips: u64,
        /// Singleton-row coefficients inside their bound that were dropped instead of fixing a
        /// column (the transported-noise case).
        pub err_singleton_drops: u64,
        /// Empty columns whose cost the cost's running error bound read as zero where the absolute
        /// [`super::FIX_TOL`] alone would have read a sign — the objective's differential.
        pub err_cost_zeros: u64,
        /// Dominated-column decisions the cost's error bound held back that the bare test would
        /// have taken.
        pub err_cost_holds: u64,
        /// Count-cache rebuilds against reuses — the option's own firing counter.
        // Count-cache rebuilds against reuses — the lever's own non-vacuity observable.
        pub dp_count_rebuilds: u64,
        pub dp_count_reuses: u64,
        /// Where a candidate's implied-free decision is actually made. The memo can only
        /// be recorded for a row none of whose candidates **consulted the layer certificate**,
        /// because `layer_side_certified` reads another row and no row-local key can see it move.
        /// So `lf_certified` is not a timing curiosity: it is the population the memo must refuse.
        /// Genuinely free (`lo == -inf && hi == +inf`) — decided before anything is read.
        pub lf_free: u64,
        /// The layer's cheap screen refused both sides, so the certificate was never consulted.
        pub lf_screen_only: u64,
        /// `layer_side_certified` was consulted at least once for this candidate.
        pub lf_certified: u64,
        /// …and it admitted the candidate (`layer_ok`), short-circuiting the row-local test.
        pub lf_layer_admitted: u64,
        /// Equality-row visits none of whose candidates consulted the certificate — the rows a
        /// sound memo may record — against the visits that did.
        pub lf_rows_memoable: u64,
        pub lf_rows_blocked: u64,
    }

    thread_local! {
        static COUNTS: RefCell<Counts> = const { RefCell::new(Counts {
            rows_scanned: 0, eq_rows: 0, cands: 0, cands_scanned: 0, fillscan_rows: 0,
            fillscan_nnz: 0, accepted: 0, refresh_calls: 0, refresh_rows: 0,
            rej_stability: 0, rej_implfree: 0, rowlocal_calls: 0, rowlocal_nnz: 0,
            rowlocal_rej_inf: 0, memo_visits: 0, memo_hits: 0, memo_visit_cands: 0,
            memo_hit_cands: 0, err_cancel_drops: 0, err_fill_skips: 0, err_singleton_drops: 0,
            err_cost_zeros: 0, err_cost_holds: 0,
            dp_count_rebuilds: 0, dp_count_reuses: 0,
            lf_free: 0, lf_screen_only: 0, lf_certified: 0, lf_layer_admitted: 0,
            lf_rows_memoable: 0, lf_rows_blocked: 0,
        }) };
    }

    pub(super) fn counts(f: impl FnOnce(&mut Counts)) {
        COUNTS.with(|c| f(&mut c.borrow_mut()));
    }

    /// Test-only reads of the accumulated state — the regression test asserts that the
    /// counters and timers survive every `run_default_impl` call of one `presolve()`.
    #[cfg(test)]
    pub(super) fn elapsed_ns(key: &str) -> u128 {
        ACC.with(|a| {
            a.borrow()
                .iter()
                .find(|(k, _)| *k == key)
                .map_or(0, |(_, ns)| *ns)
        })
    }
    #[cfg(test)]
    pub(super) fn counts_snapshot() -> Counts {
        COUNTS.with(|c| *c.borrow())
    }

    pub(super) fn report(wall: Duration) {
        let passes = PASSES.with(|p| p.get());
        let runs = RUNS.with(|r| r.get());
        ACC.with(|a| {
            let mut v = a.borrow().clone();
            // The `e*-` keys are sub-splits of `e-substitute`, not siblings of it: counting them in
            // the denominator would double-count the substitution pass. The parent wraps the
            // children by construction, so `parent >= Σ children`; taking the max anyway keeps the
            // total honest should a future call path ever time a child outside the parent region —
            // the divergence was filed on (there it was cross-run conflation, fixed by
            // reporting at the `presolve()` boundary).
            let is_child = |k: &str| {
                k.starts_with("e1-")
                    || k.starts_with("e2-")
                    || k.starts_with("e3-")
                    || k.starts_with("e4-")
            };
            let children: u128 = v
                .iter()
                .filter(|(k, _)| is_child(k))
                .map(|(_, ns)| *ns)
                .sum();
            let parent: u128 = v
                .iter()
                .find(|(k, _)| *k == "e-substitute")
                .map_or(0, |(_, ns)| *ns);
            let base: u128 = v
                .iter()
                .filter(|(k, _)| !is_child(k) && *k != "e-substitute")
                .map(|(_, ns)| *ns)
                .sum();
            let total = base + parent.max(children);
            v.sort_by_key(|x| std::cmp::Reverse(x.1)); // biggest phase first
            // `wall_ms` is the whole `presolve()` measured at its boundary — the in-band
            // denominator that lets a reader (or a gate) check the timers' coverage directly.
            eprintln!(
                "presolve-profile: runs={runs} passes={passes} timed_total_ms={:.3} wall_ms={:.3}",
                total as f64 / 1e6,
                wall.as_nanos() as f64 / 1e6
            );
            for (k, ns) in v {
                eprintln!(
                    "presolve-profile:   {k:14} {:9.3} ms  {:5.1}%",
                    ns as f64 / 1e6,
                    if total > 0 {
                        100.0 * ns as f64 / total as f64
                    } else {
                        0.0
                    }
                );
            }
        });
        COUNTS.with(|c| {
            let c = *c.borrow();
            eprintln!(
                "presolve-profile: subst rows_scanned={} eq_rows={} cands={} cands_scanned={} \
                 fillscan_rows={} fillscan_nnz={} accepted={} refresh_calls={} refresh_rows={} \
                 rej_stability={} rej_implfree={} rowlocal_calls={} rowlocal_nnz={} \
                 rowlocal_rej_inf={} memo_visits={} memo_hits={} memo_visit_cands={} \
                 lf_free={} lf_screen_only={} lf_certified={} lf_layer_admitted={} \
                 lf_rows_memoable={} lf_rows_blocked={} \
                 memo_hit_cands={} err_cancel_drops={} err_fill_skips={} \
                 err_singleton_drops={} err_cost_zeros={} err_cost_holds={}",
                c.rows_scanned,
                c.eq_rows,
                c.cands,
                c.cands_scanned,
                c.fillscan_rows,
                c.fillscan_nnz,
                c.accepted,
                c.refresh_calls,
                c.refresh_rows,
                c.rej_stability,
                c.rej_implfree,
                c.rowlocal_calls,
                c.rowlocal_nnz,
                c.rowlocal_rej_inf,
                c.memo_visits,
                c.memo_hits,
                c.memo_visit_cands,
                c.lf_free,
                c.lf_screen_only,
                c.lf_certified,
                c.lf_layer_admitted,
                c.lf_rows_memoable,
                c.lf_rows_blocked,
                c.memo_hit_cands,
                c.err_cancel_drops,
                c.err_fill_skips,
                c.err_singleton_drops,
                c.err_cost_zeros,
                c.err_cost_holds,
            );
            // The dual pin's sweep shape, separately: it answers a different question from the
            // substitution census above and a reader should not have to count columns in one line.
            eprintln!(
                "presolve-profile: dualpin count_rebuilds={} count_reuses={}",
                c.dp_count_rebuilds, c.dp_count_reuses,
            );
        });
    }
}

#[allow(clippy::too_many_arguments)] // the presolve config axes; the builder is the struct form
fn run_default(
    lp: &Model,
    aggregator: bool,
    fill: FillRules,
    multi_substitution: bool,
    drain_cursor: bool,
    implied_width_bar: Option<f64>,
    parallel_rows: bool,
    dup_cols: bool,
    // the pairwise dominated-column rule (the MIP mode only).
    pair_rule: bool,
    // Absorb zero-cost singleton columns into their row's bounds.
    absorb_slack_cols: bool,
    // Row sweeps of bound propagation a pass may take while one still tightens: 1 is one sweep.
    propagation_sweeps: u32,
    // the dominated-column rule.
    dominated_cols: bool,
    free_singleton: bool,
    implied_layer: ImpliedLayer,
    implied_lone_infinite: bool,
    dual_pin: bool,
    all_passes: bool,
    // The MIP mode's integer columns (empty: the LP presolve) and its two tolerances.
    int_cols: &[bool],
    int_tol: f64,
    int_feas_tol: f64,
) -> PresolveResult {
    // Monomorphize on whether each layer exists at all, so a lever-OFF build carries none of its
    // per-nonzero tests — not even a predictable branch. `Admit` vs `Full` stays a runtime field
    // (`impl_shield`): that branch only ever executes on the column-layer path, which does not
    // exist in the OFF monomorphization.
    macro_rules! dispatch {
        ($layer:literal, $pin:literal) => {
            run_default_impl::<{ $layer }, { $pin }>(
                lp,
                aggregator,
                fill,
                multi_substitution,
                drain_cursor,
                implied_width_bar,
                parallel_rows,
                dup_cols,
                pair_rule,
                absorb_slack_cols,
                propagation_sweeps,
                dominated_cols,
                free_singleton,
                implied_layer,
                implied_lone_infinite,
                all_passes,
                int_cols,
                int_tol,
                int_feas_tol,
            )
        };
    }
    if !dual_pin {
        return if implied_layer.is_on() {
            dispatch!(true, false)
        } else {
            dispatch!(false, false)
        };
    }
    let pinned = if implied_layer.is_on() {
        dispatch!(true, true)
    } else {
        dispatch!(false, true)
    };
    // **An infeasibility reached after a pin is not authoritative.** The pin's whole argument is
    // complementary slackness at an optimal primal-dual pair, so it is vacuous when none exists —
    // and on an UNBOUNDED primal the dual is empty, the derivation says nothing, and the pin's
    // tightening can cut the unbounded ray and leave a model that presolve then proves infeasible.
    // Reporting plain `Infeasible` there would be a wrong answer about the LP, not a lost
    // reduction. So we re-reduce with the pin OFF and return that: if the honest model is still
    // proven infeasible the conclusion stands on its own, and otherwise the solver decides
    // Unbounded vs Optimal on a model no pin touched. Conditioned on a pin having actually FIRED —
    // with `pinned_rows == 0` the reduction is the carry's and its verdict is the carry's, so there
    // is nothing to distrust and nothing to redo. `pin_fallback` records that this ran, because a
    // guard on a rare path that silently never fires would pass a status-only test while the hole
    // it was written for stays open.
    //
    // HiGHS carries the same exposure with a debug-only `assert`, which
    // compiles out of its release build; this is a deliberate divergence, not a port gap.
    if matches!(pinned.status, PresolveStatus::Infeasible) && pinned.pinned_rows > 0 {
        let mut honest = if implied_layer.is_on() {
            dispatch!(true, false)
        } else {
            dispatch!(false, false)
        };
        honest.pin_fallback = true;
        return honest;
    }
    pinned
}

#[allow(clippy::too_many_arguments)] // the presolve config axes; the builder is the struct form
fn run_default_impl<const LAYER: bool, const PIN: bool>(
    lp: &Model,
    aggregator: bool,
    fill: FillRules,
    multi_substitution: bool,
    drain_cursor: bool,
    implied_width_bar: Option<f64>,
    parallel_rows: bool,
    dup_cols: bool,
    // the pairwise dominated-column rule (the MIP mode only).
    pair_rule: bool,
    // Absorb zero-cost singleton columns into their row's bounds.
    absorb_slack_cols: bool,
    // Row sweeps of bound propagation a pass may take while one still tightens: 1 is one sweep.
    propagation_sweeps: u32,
    // the dominated-column rule.
    dominated_cols: bool,
    free_singleton: bool,
    implied_layer: ImpliedLayer,
    implied_lone_infinite: bool,
    all_passes: bool,
    int_cols: &[bool],
    int_tol: f64,
    int_feas_tol: f64,
) -> PresolveResult {
    #[cfg(feature = "presolve-profile")]
    pprof::bump_run();
    #[cfg(feature = "stats")]
    admit_probe::reset();
    let n = lp.num_cols();
    let m = lp.num_rows();
    // time the pre-loop working-form build too — the timed total should account for
    // presolve's own wall, not only the fixpoint phases.
    #[cfg(feature = "presolve-profile")]
    let _t_build = std::time::Instant::now();

    // Build the scratch working form from the input CSC.
    let mut cols: Vec<Option<Vec<(usize, f64)>>> = vec![Some(Vec::new()); n];
    let mut row_nnz = vec![0usize; m];
    let mut row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    let mut row_err: Vec<Vec<f64>> = vec![Vec::new(); m];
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
            // an input datum's bound: its decimal→binary conversion.
            row_err[i].push(UNIT_ROUNDOFF * v.abs());
        }
    }
    let rhs_err: Vec<f64> = (0..m)
        .map(|i| {
            let side = |b: f64| if b.is_finite() { b.abs() } else { 0.0 };
            UNIT_ROUNDOFF * side(lp.row_lower[i]).max(side(lp.row_upper[i]))
        })
        .collect();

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
        singleton_dirty: Vec::new(),
        row_entries,
        row_err,
        rhs_err,
        // an input datum's bound: its decimal→binary conversion.
        obj_err: lp.obj.iter().map(|c| UNIT_ROUNDOFF * c.abs()).collect(),
        obj_offset: lp.obj_offset,
        per_side_pivots: Cell::new(0),
        impl_layer: implied_layer.is_on(),
        impl_shield: implied_layer.shields_geometry(),
        impl_lone_inf: implied_lone_infinite,
        // Off: four empty vectors, no allocation, and `eff_lower`/`eff_upper` short-circuit to
        // the model's own bounds — the carry stays byte-identical.
        act_gen: Cell::new(1),
        row_type_gen: Cell::new(1),
        row_act_cache: RefCell::new(vec![(0, RowActivity::default()); m]),
        fill_scan: RefCell::new(FillScanScratch {
            dep_stamp: vec![0; n],
            seen_stamp: vec![0; n],
            dep_gen: 0,
            row_gen: 0,
        }),
        impl_col_lower: if implied_layer.is_on() {
            vec![f64::NEG_INFINITY; n]
        } else {
            Vec::new()
        },
        impl_col_upper: if implied_layer.is_on() {
            vec![f64::INFINITY; n]
        } else {
            Vec::new()
        },
        impl_src_lower: if implied_layer.is_on() {
            vec![usize::MAX; n]
        } else {
            Vec::new()
        },
        impl_src_upper: if implied_layer.is_on() {
            vec![usize::MAX; n]
        } else {
            Vec::new()
        },
        row_impl_cols: if implied_layer.is_on() {
            vec![Vec::new(); m]
        } else {
            Vec::new()
        },
        int_col: int_cols.to_vec(),
        int_tol,
        int_feas_tol,
    };
    w.refresh_singletons_all();
    // The MIP mode rounds every integer column's input box inward first, so every activity bound
    // and every reduction below reads integral bounds; a box that holds no integer is a proof.
    if !w.int_col.is_empty() {
        for j in 0..n {
            if !w.int_col[j] {
                continue;
            }
            let (lo, hi) = round_integer_bounds(w.col_lower[j], w.col_upper[j], int_tol);
            if hi < lo {
                return infeasible(n);
            }
            w.col_lower[j] = lo;
            w.col_upper[j] = hi;
        }
    }

    let mut steps: Vec<Reduction> = Vec::new();
    // reused live-entry scratch for the substitution scan — the per-candidate collect ran
    // for every live equality row on every drain call and was a top allocator source.
    let mut subst_entries: Vec<(usize, f64)> = Vec::new();
    let mut subst_errs: Vec<f64> = Vec::new();
    // The same reuse for the two sweeps that walk EVERY live row on EVERY pass — propagation (c)
    // and the dominated-constraint drop (f). Each built one fresh `Vec` per row per pass, where
    // the substitution scan above only paid it per equality row. The buffer is shared because the
    // two never hold it at once: each clears it on entry and neither calls the other.
    //
    // **Both users are pinned.** Driving the reduction-footprint pin through this failure —
    // removing one sweep's `clear()` so it reads row `i`'s entries plus every earlier row's —
    // reddens it for (c) and for (f). A third user, the forcing-row scan (h), was the one shape
    // the pin could NOT see, because the rule's reductions are made anyway and disabling it left
    // every footprint byte-identical; it is gone (ADR 0092 (the forcing-row rule is removed as
    // redundant: its reductions are made anyway at an unchanged pass count)), which is also what
    // removed the unpinned discipline. Adding a third user here re-opens that question: check the
    // pin can see it before trusting it.
    let mut sweep_entries: Vec<(usize, f64)> = Vec::new();
    // dual-pin layer: scratch allocated once and reused across passes; untouched
    // (and, under `PIN == false`, unreachable) when the lever is off.
    let mut dual_scratch = DualPinScratch::default();
    let mut pin_live = PIN;
    let mut pinned_rows = 0u32;
    let mut dominated_columns = 0u32;
    let mut free_singletons = 0u32;
    let mut probed_columns = 0u32;
    let mut dominated_twins = 0u32;
    let mut equation_singletons = 0u32;
    let mut cancelled_rows = 0u32;
    let mut lock_pinned_rows = 0u32;
    let mut implied_rows = 0u32;
    let mut dominated_pairs = 0u32;
    // live until a pass fixes nothing AND substitutes nothing — see (i) below.
    let mut dominated_live = dominated_cols;
    let obj_sign = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };

    // probe: which live rows were equalities AT INPUT, so the per-pass scan below can
    // separate input equalities from rows our own passes tighten INTO equalities ("manufactured").
    // HiGHS credits 143 doubleton-equation rows on the zero-equality 80bau3b, so it manufactures
    // mid-presolve; this measures whether we ever do.
    #[cfg(feature = "stats")]
    let input_eq: Vec<bool> = (0..m)
        .map(|i| {
            w.row_lower[i].is_finite()
                && w.row_upper[i].is_finite()
                && (w.row_upper[i] - w.row_lower[i]).abs() <= EQ_TOL
        })
        .collect();

    let mut passes: u32 = 0;
    let mut parallel_rows_live = parallel_rows;
    // Duplicate-column merge: like the parallel-row rule, twins are structural (present in the
    // input), so a DRY pass deactivates it for the rest of the fixpoint — no-pair instances pay
    // one hash-grouped scan total. (A twin pair a later reduction manufactures is missed —
    // accepted, mirroring the same accepted gap in the parallel-rows rule.)
    let mut dup_cols_live = dup_cols;
    #[cfg(feature = "presolve-profile")]
    pprof::add("w0-build", _t_build.elapsed());
    loop {
        passes += 1;
        #[cfg(feature = "presolve-profile")]
        pprof::bump_pass();
        let mut changed = false;

        // (a0): rewrite rows whose dual is provably one-signed into equations, in place.
        //
        // Runs FIRST in the pass, on the widest box the model will ever have. Order is
        // load-bearing here and in one direction only: a dual row exists exactly where a column
        // side is INFINITE, and every later rule in this pass — the singleton-row fold, the
        // propagation tightening — materializes derived bounds into the model box and so
        // *destroys* dual rows. On the raw 80bau3b that is 6315 usable dual rows against 1545
        // after three propagation rounds. Running early costs nothing and is sound for the same
        // reason it is stronger: the conclusion is about the model as it stands at that moment,
        // and a conversion valid then stays valid, because it preserves the optimal set.
        //
        // Like the parallel-row (ADR 0022 (the generalized parallel-row merge, default on)) and duplicate-column (ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor)) rules it deactivates
        // after a DRY pass, so an instance it cannot help pays exactly one O(nnz) sweep in total
        // rather than one per fixpoint pass — a cheap gate that admits a candidate
        // still buys it into the expensive scan.
        if PIN && pin_live {
            #[cfg(feature = "presolve-profile")]
            let _t = std::time::Instant::now();
            let converted = convert_dual_pin(&mut w, &mut dual_scratch, obj_sign);
            #[cfg(feature = "presolve-profile")]
            pprof::add("a0-dual-pin", _t.elapsed());
            pinned_rows += converted;
            if converted > 0 {
                changed = true;
            }
            // **FIRST PASS ONLY (the shipped shape) — this closes the input-drift channel by
            // construction rather than by a tolerance.**
            //
            // The derivation is `b = c_j / a_rj`, exact given its inputs; but `c_j` and `a_rj` are
            // themselves rewritten by earlier reductions (`col_obj[dep] -= c_pivot · sub_coeff`,
            // and the coefficient folds), so on a LATER pass the decision reads operands carrying
            // accumulated round-off, and a marginal pin could in principle be decided by drift.
            // On the FIRST pass there is no such exposure at all: `col_obj` is still `lp.obj` and
            // the matrix is still the input's, so the pin reads exact model data.
            //
            // Restricting to pass one costs nothing measurable: a one-sweep build pins 61 on
            // 80bau3b against 74 over the full fixpoint and reaches the **identical** reduced model
            // (rows 2262 → 2012, same objective) — the 13 later pins buy zero reduction. So the
            // choice is between a drift exposure guarded by a measured tolerance margin and one
            // that cannot arise, at equal reduction. `dual_pin_all_passes` re-enables the fixpoint
            // form for the gate's zero-cost assertion and for anyone who later has a reason to want
            // it — at which point the pre-registered threshold criterion re-arms (see the run page).
            // First-pass-only ⇒ never live again. All-passes ⇒ live until a dry sweep
            // (the ADR 0022 (the generalized parallel-row merge, default on) / ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor) deactivation pattern).
            pin_live = all_passes && converted > 0;
        }

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} a0-dualpin"));
        // (a) Fold singleton rows into column bounds.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        for i in 0..m {
            if !w.row_alive[i] || w.row_nnz[i] != 1 {
                continue;
            }
            let (j, a) = w.row_singleton[i].expect("singleton row has its entry");
            // A lone coefficient inside its own running error bound is round-off left by an
            // exact cancellation, not a coefficient: dividing the right-hand side by it fixes the
            // column at whatever the noise says (`2.5e-9·x = 3.2e7`, `x = 1.3e16`). The
            // entry leaves and the row becomes empty; (b) below judges its right-hand side.
            if a.abs() <= ERR_ZERO_FACTOR * w.row_col_err(i, j) {
                #[cfg(feature = "presolve-profile")]
                {
                    pprof::counts(|c| c.err_singleton_drops += 1);
                    pprof::trace_zero("singleton", i, j, a, w.row_col_err(i, j));
                }
                w.remove_row_col(i, j);
                w.row_nnz[i] -= 1;
                if let Some(ce) = w.cols[j].as_mut() {
                    ce.retain(|&(r, _)| r != i);
                }
                w.dirty_row(i);
                changed = true;
                continue;
            }
            let (lo, hi) = bound_from_singleton(w.row_lower[i], w.row_upper[i], a);
            // An integer column's bound is widened by the side's feasibility allowance before it
            // is rounded; nothing was summed, so the rounding allowance is the division's alone.
            let allow = if w.is_int(j) {
                let (side_lo, side_hi) = if a > 0.0 {
                    (w.row_lower[i], w.row_upper[i])
                } else {
                    (w.row_upper[i], w.row_lower[i])
                };
                (
                    int_allowance(w.int_feas_tol, side_lo, 0.0, a, lo),
                    int_allowance(w.int_feas_tol, side_hi, 0.0, a, hi),
                )
            } else {
                (0.0, 0.0)
            };
            if tighten_col(&mut w, j, lo, hi, allow) == BoundChange::Infeasible {
                return infeasible_after(n, pinned_rows);
            }
            drop_row(&mut w, i);
            changed = true;
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("a-singleton", _t.elapsed());

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} a-singleton"));
        // (b) Drop empty rows.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        for i in 0..m {
            if !w.row_alive[i] || w.row_nnz[i] != 0 {
                continue;
            }
            // an empty row excludes 0 only if it does so by more than the primal-feasibility
            // tolerance — below it, the simplex would call the (empty) activity feasible — and by
            // more than its right-hand side's own running error bound (a constant that cancelled
            // to round-off is not a proof either way).
            let tol = PRIMAL_FEAS_TOL.max(ERR_ZERO_FACTOR * w.rhs_err[i]);
            if w.row_lower[i] > tol || w.row_upper[i] < -tol {
                return infeasible_after(n, pinned_rows);
            }
            #[cfg(feature = "presolve-profile")]
            if w.row_lower[i] > PRIMAL_FEAS_TOL || w.row_upper[i] < -PRIMAL_FEAS_TOL {
                // excluded 0 beyond the engine's tolerance but not beyond its own bound: the
                // absolute rule would have called this a proof.
                pprof::trace_zero("rhs", i, usize::MAX, w.row_lower[i], w.rhs_err[i]);
            }
            drop_row(&mut w, i);
            changed = true;
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("b-empty", _t.elapsed());

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} b-empty"));
        // (c) Tighten bounds by constraint propagation.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        let mut structural = false;
        let mut _pb = propagate_bounds::<LAYER>(
            &mut w,
            implied_width_bar,
            &mut sweep_entries,
            &mut structural,
        );
        // Another sweep runs while the last one closed a box: only a closure enables a reduction
        // (the fixed-column rule), and narrowing alone can creep on for many sweeps. An
        // infeasibility ends it at once and is read below.
        let mut sweeps = 1;
        while _pb == BoundChange::Tightened && structural && sweeps < propagation_sweeps {
            structural = false;
            _pb = propagate_bounds::<LAYER>(
                &mut w,
                implied_width_bar,
                &mut sweep_entries,
                &mut structural,
            );
            sweeps += 1;
        }
        #[cfg(feature = "presolve-profile")]
        if std::env::var_os("EINHEIT_PRESOLVE_TRACE").is_some() {
            eprintln!("presolve.propagation pass={passes} sweeps={sweeps}");
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("c-propagate", _t.elapsed());
        // Under the layer the pin gets a second turn AFTER propagation: the certified-redundant
        // sides that give a boxed column a dual constraint exist only once the pass has derived
        // the layer's bounds, and the top-of-pass pin ran before any of them did. The dual box
        // read here is the same derivation, one stage later; a row it pins is tight by
        // complementary slackness in the equivalent model the redundancy reading describes.
        //
        // It gets its OWN timer. It used to sit inside the `c-propagate` region, so a whole dual-pin
        // sweep — six `resize`s, the row-type box build, and a walk of every column's entries —
        // was reported as propagation. On the shipped carry this stage runs TWICE a pass and only
        // one of them was ever attributed to it, which is enough to send a reader at the wrong
        // stage: `a0-dual-pin` reads 0.5–1.2% of presolve while the pin's measured cost on a cell
        // where it fires nothing is 1.2% of the whole SOLVE.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        if PIN && LAYER {
            let converted = convert_dual_pin(&mut w, &mut dual_scratch, obj_sign);
            pinned_rows += converted;
            if converted > 0 {
                changed = true;
            }
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("c2-dual-pin-post", _t.elapsed());
        if _pb == BoundChange::Infeasible {
            return infeasible_after(n, pinned_rows);
        }

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} c-propagate"));
        // (d) Remove fixed columns.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        // The columns this sweep fixes leave their rows together at its end.
        let mut sweep = FixedSweep::default();
        for j in 0..n {
            if w.cols[j].is_none() {
                continue;
            }
            // (d0) empty columns — a live column with no live row (a substitution folded its
            // last row away, or every row it lived in was dropped) constrains nothing, so it is
            // fixed at the bound its cost favours: the lower bound under a positive cost, the
            // upper under a negative one, the box point nearest zero under none. A favoured
            // bound that is infinite means the objective is unbounded along the column, which is
            // the simplex's verdict to give, so the column is left in place for it. Armed with
            // the per-side admission, which is what produces empty columns in the shipped
            // pipeline.
            if fill.implied_free_per_side && w.cols[j].as_ref().is_some_and(Vec::is_empty) {
                let cost = obj_sign * w.col_obj[j];
                let (lo, hi) = (w.col_lower[j], w.col_upper[j]);
                // A cost inside its own error bound is zero: transfers that cancel in the model's
                // data leave a residual whose sign means nothing.
                let zero = FIX_TOL.max(ERR_ZERO_FACTOR * w.obj_err[j]);
                #[cfg(feature = "presolve-profile")]
                if cost.abs() > FIX_TOL && cost.abs() <= zero {
                    pprof::counts(|c| c.err_cost_zeros += 1);
                    pprof::trace_zero("cost", usize::MAX, j, cost, w.obj_err[j]);
                }
                let value = if cost > zero {
                    lo
                } else if cost < -zero {
                    hi
                } else if lo <= 0.0 && 0.0 <= hi {
                    0.0
                } else if lo > 0.0 {
                    lo
                } else {
                    hi
                };
                if value.is_finite() {
                    w.obj_offset += w.col_obj[j] * value;
                    sweep.remove(&mut w, j, value);
                    steps.push(Reduction::Fixed { orig_col: j, value });
                    changed = true;
                    continue;
                }
            }
            // reason on the EFFECTIVE box (model ∩ implied layer). A column the layer
            // pins is genuinely pinned in every feasible point, and fixing it materializes the
            // bound by construction (the column leaves the model with its value recorded).
            let (eff_lo, eff_hi) = (w.eff_lower::<LAYER>(j), w.eff_upper::<LAYER>(j));
            if eff_hi < eff_lo - PRIMAL_FEAS_TOL {
                return infeasible_after(n, pinned_rows);
            }
            // the EFFECTIVE box (model ∩ implied layer) can cross by less than the
            // primal-feasibility tolerance without that being a proof. Such a column is fixed, not
            // infeasible — at the midpoint, so neither crossed side is favoured. The
            // already-fixed case below is untouched and still fixes at `eff_lo`, so no column that
            // presolved before changes value.
            if eff_hi < eff_lo {
                let value = 0.5 * (eff_lo + eff_hi);
                w.obj_offset += w.col_obj[j] * value;
                sweep.remove(&mut w, j, value);
                steps.push(Reduction::Fixed { orig_col: j, value });
                changed = true;
                continue;
            }
            if (eff_hi - eff_lo).abs() <= FIX_TOL {
                let value = eff_lo;
                w.obj_offset += w.col_obj[j] * value;
                sweep.remove(&mut w, j, value);
                steps.push(Reduction::Fixed { orig_col: j, value });
                changed = true;
            }
        }
        sweep.finish(&mut w);
        #[cfg(feature = "presolve-profile")]
        pprof::add("d-fixed", _t.elapsed());

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} d-fixed"));
        // (d2) — absorb ZERO-COST SINGLETON COLUMNS into their row's bounds.
        //
        // The column-side dual of (a). A column living in exactly one row with no objective
        // coefficient is a slack: nothing rewards moving it and only that row constrains it, so its
        // whole reach `a·[lo, hi]` can be carried by the row's own bounds and the column dropped —
        // removing a COLUMN while KEEPING the row. In `[A | −I]` form such a column is effectively a
        // second logical for its row, which is why the field removes them — on a model whose
        // singleton columns are almost all zero-cost this is the whole gap.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        if absorb_slack_cols {
            for j in 0..n {
                let Some(entries) = w.cols[j].as_ref() else {
                    continue;
                };
                if entries.len() != 1 {
                    continue;
                }
                // A cost on the column would make its VALUE matter, and choosing it then needs the
                // implied-free / dual-sign argument (the dual-sign reduction the field applies). Out of scope here:
                // this arm is exactly the free ones.
                if w.col_obj[j].abs() > FIX_TOL {
                    continue;
                }
                // An integer slack's contribution to its row is a lattice of points, not the
                // interval the widened row bounds would stand for.
                if w.is_int(j) {
                    continue;
                }
                let (i, a) = entries[0];
                if !w.row_alive[i] || a == 0.0 {
                    continue;
                }
                let (col_lo, col_hi) = (w.col_lower[j], w.col_upper[j]);
                // An unbounded slack makes its row side non-binding rather than merely wider. That
                // is still correct — the widened side goes infinite and the row is later dropped as
                // redundant — but only if BOTH the box and the arithmetic below stay finite-safe.
                let (t_lo, t_hi) = if a > 0.0 {
                    (a * col_lo, a * col_hi)
                } else {
                    (a * col_hi, a * col_lo)
                };
                let (row_lo, row_hi) = (w.row_lower[i], w.row_upper[i]);
                // Widen: rest ∈ [row_lo − t_hi, row_hi − t_lo].
                let new_lo = if row_lo.is_finite() && t_hi.is_finite() {
                    row_lo - t_hi
                } else {
                    f64::NEG_INFINITY
                };
                let new_hi = if row_hi.is_finite() && t_lo.is_finite() {
                    row_hi - t_lo
                } else {
                    f64::INFINITY
                };
                // Record the row's OTHER live terms so postsolve can rebuild the activity.
                let deps: Vec<(usize, f64)> = w.row_entries[i]
                    .iter()
                    .filter(|&&(col, _)| col != j)
                    .copied()
                    .collect();
                steps.push(Reduction::SlackAbsorbed {
                    orig_col: j,
                    coeff: a,
                    col_lo,
                    col_hi,
                    row_lo,
                    row_hi,
                    deps,
                });
                // Drop the column, then seat the widened bounds (the helper subtracts a *fixed*
                // contribution, which is not what happens here, so do the bookkeeping directly).
                w.cols[j] = None;
                w.bump_row_type_gen();
                w.bump_row_type_gen();
                w.row_nnz[i] -= 1;
                w.remove_row_col(i, j);
                w.row_lower[i] = new_lo;
                w.row_upper[i] = new_hi;
                w.bump_row_type_gen();
                // `j` is a singleton column, so row `i` is the only row its death touches.
                w.dirty_row(i);
                w.refresh_singletons();
                changed = true;
            }
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("d2-absorb", _t.elapsed());

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} d2-absorb"));
        // The lock pin (the MIP mode only, with the dual pin): a row that is a continuous column's
        // only lock in a direction its cost does not oppose is tight at some optimum, so it becomes
        // an equation.
        if PIN && !w.int_col.is_empty() {
            let n_pin = pin_by_locks(&mut w, obj_sign);
            if n_pin > 0 {
                lock_pinned_rows += u32::try_from(n_pin).unwrap_or(u32::MAX);
                changed = true;
            }
        }
        // Simple probing (the MIP mode only): an equation one integer member splits in half puts
        // every other member on a bound, so each is substituted onto that member.
        let mut probed_this_pass = false;
        if !w.int_col.is_empty() {
            let n_probed = simple_probing(&mut w, &mut steps);
            if n_probed > 0 {
                probed_columns += u32::try_from(n_probed).unwrap_or(u32::MAX);
                probed_this_pass = true;
                changed = true;
            }
        }
        // Column singletons out of their equation (the MIP mode only): the row takes the
        // singleton's box, the other members its cost.
        if !w.int_col.is_empty() {
            let n_single = substitute_equation_singletons(&mut w, &mut steps);
            if n_single > 0 {
                equation_singletons += u32::try_from(n_single).unwrap_or(u32::MAX);
                probed_this_pass = true;
                changed = true;
            }
        }
        // the dominated-column rule (i) reads whether this pass substituted anything: a
        // substitution's cost transfer is what creates new domination, so a pass with neither a
        // fix nor a substitution is the rule's fixpoint and retires it for the rest of the run.
        if free_singleton {
            let n_sub = substitute_free_singletons::<LAYER>(&mut w, &mut steps);
            if n_sub > 0 {
                free_singletons += n_sub;
                changed = true;
            }
        }
        let steps_before_e = steps.len();
        // (e) Substitute one variable out via an equality row per outer pass
        //     (doubleton always; longer aggregator/free-column rows only when
        //     opted in; re-enter for fixpoint).
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        // multi-substitution: greedily drain every currently-eligible substitution in this
        // pass. The drain RESUMES from the last substituted row instead of re-scanning
        // from row 0 per acceptance (the prototype's rescan was an accidental quadratic —
        // 26.6% of greenbea's post-flip wall). A row behind the cursor made newly eligible by
        // cancellation is picked up by the next outer fixpoint pass (`changed` guarantees one),
        // so the drained set converges to the same fixpoint family; the substitution ORDER can
        // differ, hence the same-optimum gate. Single mode takes at most one from row 0,
        // byte-identically.
        let mut cursor = 0usize;
        loop {
            match reduce_one_substitution(
                &mut w,
                m,
                aggregator,
                fill,
                cursor,
                &mut subst_entries,
                &mut subst_errs,
            ) {
                Err(()) => return infeasible_after(n, pinned_rows),
                Ok(Some((step, at))) => {
                    steps.push(step);
                    changed = true;
                    if multi_substitution {
                        // seam: cursor mode resumes AT the substituted row (now dead, an
                        // O(1) skip) — every later row is scanned against the updated state
                        // exactly as the rescan did; rescan mode (the pre-carry) restarts
                        // at row 0 per acceptance.
                        cursor = if drain_cursor { at } else { 0 };
                        continue;
                    }
                }
                Ok(None) => {}
            }
            break;
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("e-substitute", _t.elapsed());
        // A probing substitution transfers cost onto its pivot as the others do.
        let substituted_this_pass = steps.len() > steps_before_e || probed_this_pass;

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} e-subst"));
        // (f) Drop dominated constraints.
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        let _dd = drop_dominated_constraints::<LAYER>(&mut w, &mut sweep_entries);
        #[cfg(feature = "presolve-profile")]
        pprof::add("f-dominated", _t.elapsed());
        changed |= _dd;

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} f-dominated"));
        // (g) Dependent-equation removal — drop equality rows that are scalar
        //     multiples of another live equality row (the redundant row adds no
        //     constraint; dropping it shrinks the basis the solver must maintain).
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        // the generalized parallel-row merge subsumes the equality-only pass while it
        // still fires; twins are structural (present in the input), so a DRY pass deactivates
        // it for the rest of the fixpoint and the cheaper equality-only pass resumes — the
        // no-pair instances then pay one hash-grouped scan total, not one per pass. (A twin
        // pair a later substitution manufactures is missed — accepted; the equality pass still
        // covers the dependent-equality case the fixpoint originally handled.) Off is the
        // byte-identical carry.
        let _de = if parallel_rows_live {
            let r = merge_parallel_rows(&mut w);
            if matches!(r, Ok(false)) {
                parallel_rows_live = false;
            }
            r
        } else {
            remove_dependent_equations(&mut w)
        };
        #[cfg(feature = "presolve-profile")]
        pprof::add("g-depeq", _t.elapsed());
        match _de {
            Err(()) => return infeasible_after(n, pinned_rows),
            Ok(dropped) => changed |= dropped,
        }

        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} g-parallel"));
        // (g1) Non-zero cancellation (the MIP mode only): a row containing an equation's support
        // at a common multiple loses that support.
        if !w.int_col.is_empty() {
            let n_cancel = cancel_contained_equations(&mut w);
            if n_cancel > 0 {
                cancelled_rows += u32::try_from(n_cancel).unwrap_or(u32::MAX);
                changed = true;
            }
        }
        // Row dominance (the MIP mode only): a `≤` row another row containing its support implies
        // is dropped.
        if !w.int_col.is_empty() {
            let n_implied = drop_implied_rows(&mut w);
            if n_implied > 0 {
                implied_rows += u32::try_from(n_implied).unwrap_or(u32::MAX);
                changed = true;
            }
        }
        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} g1-cancel"));
        // (g2) Duplicate-column merge, as HiGHS does it. Runs while live; a dry
        //      pass deactivates it (twins are structural — see `dup_cols_live` above).
        #[cfg(feature = "presolve-profile")]
        let _t = std::time::Instant::now();
        if dup_cols_live {
            let merged = merge_duplicate_cols(&mut w, &mut steps);
            if !merged {
                dup_cols_live = false;
            }
            changed |= merged;
        }
        #[cfg(feature = "presolve-profile")]
        pprof::add("g2-dupcols", _t.elapsed());
        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} g2-dupcols"));
        // (g3) Dominated integer twins (the MIP mode only): of identical integer columns, each but
        // the cheapest is fixed at its lower bound where a row forbids it and the cheapest both
        // moving up.
        if !w.int_col.is_empty() {
            let fixed = fix_dominated_twins(&mut w, obj_sign, &mut steps);
            if fixed > 0 {
                dominated_twins += u32::try_from(fixed).unwrap_or(u32::MAX);
                changed = true;
            }
        }
        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} g3-twins"));
        // (g4) Dominated columns, the pairwise form (the MIP mode only): a column another column
        // dominates is fixed where the other's bound in the moving direction is free or implied.
        if pair_rule && !w.int_col.is_empty() {
            let fixed = fix_dominated_pairs(&mut w, obj_sign, &mut steps);
            if fixed > 0 {
                dominated_pairs += u32::try_from(fixed).unwrap_or(u32::MAX);
                changed = true;
            }
        }
        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} g4-pairs"));

        // (i) dominated columns — fixed at the bound their reduced cost's sign favours over the
        // implied row-dual box. Last in the pass on purpose: the substitutions above transfer a
        // pivot's cost onto its deps, and that transferred cost is what makes a column
        // dominated (maros-r7's 835 read `0` before (e) and `835` after it), while every fix here
        // can leave a singleton row for (a) on the next pass. Two O(nnz) sweeps — the box and
        // the columns — per pass while it can still fire: a pass that fixed nothing and
        // substituted nothing (no new cost transfer) retires the rule for the rest of the run —
        // the admission-cost discipline of
        // ADR 0022 (the generalized parallel-row merge, default on) and
        // ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor),
        // so an instance it cannot help pays the sweeps only until the substitutions settle.
        if dominated_live {
            #[cfg(feature = "presolve-profile")]
            let _t = std::time::Instant::now();
            let fixed = fix_dominated_columns(&mut w, &mut dual_scratch, obj_sign, &mut steps);
            #[cfg(feature = "presolve-profile")]
            pprof::add("i-dominated", _t.elapsed());
            dominated_columns += fixed;
            if fixed > 0 {
                changed = true;
            } else if !substituted_this_pass {
                dominated_live = false;
            }
        }
        #[cfg(feature = "presolve-profile")]
        xstar_probe::check(&w, &format!("p{passes} i-dominated"));

        // probe: per-pass equality census. `manufactured` = live rows that are equalities
        // now but were not at input — the writers that can shrink a row's bound gap are the (g)
        // parallel-row bound intersection, the dual pin, and fixed-column RHS shifts (they move
        // both bounds equally). Substitution (e) runs BEFORE (g) in a pass, so a row manufactured
        // in pass p is reachable by (e) in pass p+1 iff the fixpoint continues — the pass index
        // printed here answers reachability directly.
        #[cfg(feature = "stats")]
        {
            let mut live_eq = 0usize;
            let mut manufactured = 0usize;
            for (i, &was_eq) in input_eq.iter().enumerate() {
                if !w.row_alive[i] {
                    continue;
                }
                if w.row_lower[i].is_finite()
                    && w.row_upper[i].is_finite()
                    && (w.row_upper[i] - w.row_lower[i]).abs() <= EQ_TOL
                {
                    live_eq += 1;
                    if !was_eq {
                        manufactured += 1;
                    }
                }
            }
            eprintln!(
                "probe.eq_rows pass={passes} live_eq={live_eq} manufactured={manufactured} \
                 changed={changed}"
            );
        }

        if !changed {
            break;
        }
    }

    // non-vacuity + geometry census. `admits` is the lever's fire count (pivots the layer
    // form admitted that the row-local derivation rejects); `boxed` is the shape the SIMPLEX is
    // handed — the probe's headline, counted here on the presolved column bounds so it is
    // readable without the `iter-profile` build.
    #[cfg(feature = "stats")]
    {
        let mut boxed = 0usize;
        let mut live = 0usize;
        let mut seated = 0usize;
        for j in 0..n {
            if w.cols[j].is_none() {
                continue;
            }
            live += 1;
            let (lo, hi) = (w.col_lower[j], w.col_upper[j]);
            if lo.is_finite() && hi.is_finite() && lo < hi {
                boxed += 1;
            }
            if implied_layer.is_on()
                && ((w.impl_col_lower[j].is_finite() && w.impl_col_lower[j] <= lo)
                    || (w.impl_col_upper[j].is_finite() && w.impl_col_upper[j] >= hi))
            {
                seated += 1;
            }
        }
        eprintln!(
            "probe.implied_layer mode={implied_layer:?} admits={} live_cols={live} \
             boxed_cols={boxed} seated_cols={seated}",
            admit_probe::get()
        );
    }

    #[cfg(feature = "presolve-profile")]
    let _t_emit = std::time::Instant::now();
    let (model, kept_cols) = emit(lp, &w);
    #[cfg(feature = "presolve-profile")]
    pprof::add("z-emit", _t_emit.elapsed());
    PresolveResult {
        status: PresolveStatus::Reduced,
        model,
        reductions: Reductions {
            orig_num_cols: n,
            kept_cols,
            steps,
            mip_mode: false,
        },
        passes,
        pinned_rows,
        pin_fallback: false,
        per_side_pivots: w.per_side_pivots.get(),
        dominated_columns,
        free_singletons,
        probed_columns,
        dominated_twins,
        equation_singletons,
        cancelled_rows,
        lock_pinned_rows,
        implied_rows,
        dominated_pairs,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundChange {
    Unchanged,
    Tightened,
    Infeasible,
}

/// An integer column's box `[lo, hi]` rounded inward to the integers it holds, a value within
/// `int_tol` of an integer counting as that integer: `[⌈lo − int_tol⌉, ⌊hi + int_tol⌋]`. An
/// infinite side stays infinite. The result is empty (`hi < lo`) exactly when the box holds no
/// integer, which proves infeasibility for an integer column.
#[must_use]
pub fn round_integer_bounds(lo: f64, hi: f64, int_tol: f64) -> (f64, f64) {
    let lo = if lo.is_finite() {
        (lo - int_tol).ceil()
    } else {
        lo
    };
    let hi = if hi.is_finite() {
        (hi + int_tol).floor()
    } else {
        hi
    };
    (lo, hi)
}

/// Relative rounding allowance on everything a derived bound summed: a bound `q` derived from a
/// row side whose terms total `mag` in magnitude may be off by `INT_ROUNDING_REL · (mag/|a| + |q|)`.
/// A compensated sum is accurate to a few units in the last place (`~1e-16 · mag`); this allows
/// four orders of magnitude more. Node propagation that derives integer bounds uses the same rule
/// and constant, so the root presolve and the nodes agree on an integer column's box.
pub const INT_ROUNDING_REL: f64 = 1e-12;

/// How far the true value of a bound `q = (side − rest) / a` can lie beyond the computed one, for
/// an integer column (the MIP mode): the side's feasibility allowance
/// `feas_tol · max(1, |side|)` — a point violating the row by that much is still feasible to the
/// solver — plus [`INT_ROUNDING_REL`] of what the side summed (`mag` over the other members, and
/// the side itself), both scaled by `1/|a|`, plus the division's own rounding.
#[inline]
fn int_allowance(feas_tol: f64, side: f64, mag: f64, a: f64, q: f64) -> f64 {
    let side_slack = feas_tol * side.abs().max(1.0) + INT_ROUNDING_REL * (mag + side.abs());
    side_slack / a.abs() + INT_ROUNDING_REL * q.abs()
}

fn bound_from_singleton(row_lo: f64, row_hi: f64, a: f64) -> (f64, f64) {
    if a > 0.0 {
        (row_lo / a, row_hi / a)
    } else {
        (row_hi / a, row_lo / a)
    }
}

/// Tighten column `j`'s box to `[lo, hi]`. On an integer column (the MIP mode) the pair is first
/// widened by `allow = (below lo, above hi)` — how far the true bound can lie beyond the computed
/// one ([`int_allowance`]) — and then rounded inward, so the integer points kept are at least
/// those the true bound keeps. A continuous column takes `lo`/`hi` as given and ignores `allow`.
fn tighten_col(w: &mut Working, j: usize, lo: f64, hi: f64, allow: (f64, f64)) -> BoundChange {
    let (lo, hi) = if w.is_int(j) {
        round_integer_bounds(lo - allow.0, hi + allow.1, w.int_tol)
    } else {
        (lo, hi)
    };
    let mut changed = false;
    if lo > w.col_lower[j] + FIX_TOL {
        w.col_lower[j] = lo;
        w.bump_act_gen();
        changed = true;
    }
    if hi < w.col_upper[j] - FIX_TOL {
        w.col_upper[j] = hi;
        w.bump_act_gen();
        changed = true;
    }
    if w.col_upper[j] < w.col_lower[j] - PRIMAL_FEAS_TOL {
        return BoundChange::Infeasible;
    }
    // A crossing WITHIN the primal-feasibility tolerance is numerical slop in the data, not a
    // proof — the simplex would accept such a point. Snap the box shut instead of handing
    // the solver an inverted one: collapsing to the midpoint leaves both original sides violated
    // by at most half the tolerance, and favours neither the derived bound nor the model's.
    if w.col_upper[j] < w.col_lower[j] {
        let mid = 0.5 * (w.col_lower[j] + w.col_upper[j]);
        w.col_lower[j] = mid;
        w.col_upper[j] = mid;
        w.bump_act_gen();
        changed = true;
    }
    if changed {
        BoundChange::Tightened
    } else {
        BoundChange::Unchanged
    }
}

/// **provenance rule — seat the implied bound a reduction is about to CONSUME.**
///
/// The layer's whole point is that a bound implied by rows that *stay* never reaches the solver's
/// box. But a reduction that **removes** a row or column because that bound holds has consumed
/// it: the emitted model would no longer enforce what the reduction leaned on. So the moment a
/// row-dropping or column-fixing rule decides on the strength of an effective bound, the sides it
/// used are materialized into `col_lower`/`col_upper`. Materializing a valid consequence never
/// cuts a feasible point, so this is sound in both directions; it just costs box shape exactly
/// where — and only where — something downstream depended on it.
///
/// This is the provenance predicate a load-bearing box geometry asks for, and the reason this is
/// not another attempt at deleting the bound outright, which left no consumer able to have it.
fn seat_implied<const LAYER: bool>(w: &mut Working, j: usize, lower: bool, upper: bool) {
    if !LAYER {
        return;
    }
    if lower && w.impl_col_lower[j] > w.col_lower[j] {
        w.col_lower[j] = w.impl_col_lower[j];
        w.bump_act_gen();
    }
    if upper && w.impl_col_upper[j] < w.col_upper[j] {
        w.col_upper[j] = w.impl_col_upper[j];
        w.bump_act_gen();
    }
}

/// A row's activity interval `[act_min, act_max]` over its members' boxes, kept in the form every
/// activity-based reduction must read it: **infinite contributions counted, finite ones summed with
/// compensation** ([`Compensated`]). Nothing infinite ever enters a floating sum (a `−∞ + ∞ = NaN`
/// would silently disable a row's propagation for the rest of a pass), and a member's residual is
/// [`Compensated::value_without`].
// A row's activity interval `[act_min, act_max]` over its members' boxes, kept in the form
// every activity-based reduction must read it: **infinite contributions counted, finite ones
// summed with compensation** ([`Compensated`]). Nothing infinite ever enters a floating sum
// (the carry's `−∞ + ∞ = NaN` silently disabled a row's propagation for the rest of a pass), and
// a member's residual is [`Compensated::value_without`] — the read that needed.
#[derive(Clone, Copy, Default)]
struct RowActivity {
    fin_min: Compensated,
    fin_max: Compensated,
    inf_min: u32,
    inf_max: u32,
}

impl RowActivity {
    /// Build from the members' effective boxes.
    fn of<const LAYER: bool>(w: &Working, entries: &[(usize, f64)]) -> Self {
        let mut act = Self {
            fin_min: Compensated::default(),
            fin_max: Compensated::default(),
            inf_min: 0,
            inf_max: 0,
        };
        for &(j, a) in entries {
            let (cl, cu) = (w.eff_lower::<LAYER>(j), w.eff_upper::<LAYER>(j));
            let (min_b, max_b) = if a > 0.0 { (cl, cu) } else { (cu, cl) };
            if min_b.is_finite() {
                act.fin_min.add(a * min_b);
            } else {
                act.inf_min += 1;
            }
            if max_b.is_finite() {
                act.fin_max.add(a * max_b);
            } else {
                act.inf_max += 1;
            }
        }
        act
    }

    /// [`of_model`](Self::of_model) over row `k`'s live members, read off the maintained row
    /// index (stale entries of removed columns filtered).
    fn of_model_row(w: &Working, k: usize) -> Self {
        let mut act = Self::default();
        for &(j, a) in &w.row_entries[k] {
            if w.cols[j].is_none() {
                continue;
            }
            let (cl, cu) = (w.col_lower[j], w.col_upper[j]);
            let (min_b, max_b) = if a > 0.0 { (cl, cu) } else { (cu, cl) };
            if min_b.is_finite() {
                act.fin_min.add(a * min_b);
            } else {
                act.inf_min += 1;
            }
            if max_b.is_finite() {
                act.fin_max.add(a * max_b);
            } else {
                act.inf_max += 1;
            }
        }
        act
    }

    /// Build from the members' MODEL boxes (`col_lower` / `col_upper`), the box the row-local
    /// implied-free derivation reasons on regardless of the layer.
    fn of_model(w: &Working, entries: &[(usize, f64)]) -> Self {
        let mut act = Self {
            fin_min: Compensated::default(),
            fin_max: Compensated::default(),
            inf_min: 0,
            inf_max: 0,
        };
        for &(j, a) in entries {
            let (cl, cu) = (w.col_lower[j], w.col_upper[j]);
            let (min_b, max_b) = if a > 0.0 { (cl, cu) } else { (cu, cl) };
            if min_b.is_finite() {
                act.fin_min.add(a * min_b);
            } else {
                act.inf_min += 1;
            }
            if max_b.is_finite() {
                act.fin_max.add(a * max_b);
            } else {
                act.inf_max += 1;
            }
        }
        act
    }

    /// One member's box moved from `old` to `new` (coefficient `a`): retire its old contribution
    /// and add the new one, each as its own exactly-formed product — never as the difference
    /// `a·(new − old)`, which is the very subtraction that cancelled (e.g. `16 − 1.15e18` is
    /// `−1.15e18` in f64). Neumaier's compensation carries the low-order parts through the
    /// retire-and-add, so the running value stays exact to second order; against the O(row) rebuild
    /// this is O(1) per tightening, which matters on long rows that tighten hundreds of members per
    /// visit.
    // One member's box moved from `old` to `new` (coefficient `a`): retire its old contribution
    // and add the new one, each as its own exactly-formed product — never as the difference
    // `a·(new − old)`, which is the very subtraction that cancelled (e.g. `16 − 1.15e18` is
    // `−1.15e18` in f64). Neumaier's compensation carries the low-order parts through the
    // retire-and-add, so the running value stays exact to second order; against the O(row)
    // rebuild this is O(1) per tightening — a long row (eil33-2's 1400-nnz rows) tightens
    // hundreds of members per visit, and the rebuild read as +90 ms on that cell.
    #[inline]
    fn retighten(&mut self, a: f64, old: (f64, f64), new: (f64, f64)) {
        let (old_min, old_max) = if a > 0.0 { old } else { (old.1, old.0) };
        let (new_min, new_max) = if a > 0.0 { new } else { (new.1, new.0) };
        if old_min.is_finite() {
            self.fin_min.add(-(a * old_min));
        } else {
            self.inf_min -= 1;
        }
        if new_min.is_finite() {
            self.fin_min.add(a * new_min);
        } else {
            self.inf_min += 1;
        }
        if old_max.is_finite() {
            self.fin_max.add(-(a * old_max));
        } else {
            self.inf_max -= 1;
        }
        if new_max.is_finite() {
            self.fin_max.add(a * new_max);
        } else {
            self.inf_max += 1;
        }
    }

    /// The deps' activity interval for the row-local implied-free test — every member EXCEPT the
    /// candidate, where only the *deps'* boxes decide finiteness: a candidate whose own box is
    /// one-sided still gets a finite deps interval when it is the row's only unbounded member. That
    /// is the exact reach of the row-local test (it sums the deps and never looks at the
    /// candidate's box), distinct from [`Self::residual`]'s propagation semantics.
    // The deps' activity interval for the row-local implied-free test — every member EXCEPT the
    // candidate, where only the *deps'* boxes decide finiteness: a candidate whose own box is
    // one-sided still gets a finite deps interval when it is the row's only unbounded member.
    // That is the carry's exact reach for this test (it summed the deps and never looked at the
    // candidate's box), distinct from [`Self::residual`]'s propagation semantics.
    #[inline]
    fn residual_deps(&self, a: f64, cl: f64, cu: f64) -> (f64, f64) {
        let (min_b, max_b) = if a > 0.0 { (cl, cu) } else { (cu, cl) };
        let rest_min = if min_b.is_finite() {
            if self.inf_min == 0 {
                self.fin_min.value_without(a * min_b)
            } else {
                f64::NEG_INFINITY
            }
        } else if self.inf_min == 1 {
            self.fin_min.value()
        } else {
            f64::NEG_INFINITY
        };
        let rest_max = if max_b.is_finite() {
            if self.inf_max == 0 {
                self.fin_max.value_without(a * max_b)
            } else {
                f64::INFINITY
            }
        } else if self.inf_max == 1 {
            self.fin_max.value()
        } else {
            f64::INFINITY
        };
        (rest_min, rest_max)
    }

    /// `(rest_min, rest_max)`: the activity interval of every member EXCEPT the one with
    /// coefficient `a` and box `[cl, cu]`. An end is `±∞` — "no bound can be derived" — as soon as
    /// ANY member (this one included) is unbounded on it. A bound could still be derived for the
    /// lone unbounded member, but materialized into the model it turns a free column non-free and
    /// blocks the aggregator; the implied layer is where that bound is kept.
    // `(rest_min, rest_max)`: the activity interval of every member EXCEPT the one with
    // coefficient `a` and box `[cl, cu]`. An end is `±∞` — "no bound can be derived" — as soon
    // as ANY member (this one included) is unbounded on it. That is exactly the carry's reach:
    // its naive `act − own` was `±∞` or `NaN` in those cases and the derivation skipped. (HiGHS
    // would still derive a bound for the lone unbounded member — but it keeps the result in an
    // implied layer; materialized into the model it turns a free column non-free and blocks the
    // aggregator, which is's lever, not this fix.)
    #[inline]
    fn residual(&self, a: f64, cl: f64, cu: f64) -> (f64, f64) {
        let (min_b, max_b) = if a > 0.0 { (cl, cu) } else { (cu, cl) };
        let rest_min = if self.inf_min == 0 {
            self.fin_min.value_without(a * min_b)
        } else {
            f64::NEG_INFINITY
        };
        let rest_max = if self.inf_max == 0 {
            self.fin_max.value_without(a * max_b)
        } else {
            f64::INFINITY
        };
        (rest_min, rest_max)
    }
}

/// Whether a tightening from `before` to `after` closed the column's box, so the fixed-column rule
/// can remove it. Only a closure earns another sweep: a narrower finite box enables nothing on its
/// own and can creep on for many sweeps, and a newly finite side costs reductions that read an
/// infinite one (a dual pin needs it, an implied-free test reads it as redundant).
fn is_structural(before: (f64, f64), after: (f64, f64)) -> bool {
    after.1 - after.0 <= FIX_TOL && before.1 - before.0 > FIX_TOL
}

fn propagate_bounds<const LAYER: bool>(
    w: &mut Working,
    implied_width_bar: Option<f64>,
    entries_scratch: &mut Vec<(usize, f64)>,
    structural: &mut bool,
) -> BoundChange {
    let m = w.row_lower.len();
    let mut any = BoundChange::Unchanged;
    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] < 2 {
            continue;
        }
        // Use the maintained row index; filter stale entries from removed columns — into the
        // caller's reused buffer, so a pass costs no allocation however many rows are live.
        entries_scratch.clear();
        entries_scratch.extend(
            w.row_entries[i]
                .iter()
                .filter(|&&(j, _)| w.cols[j].is_some())
                .copied(),
        );
        if entries_scratch.len() < 2 {
            continue;
        }
        let entries: &[(usize, f64)] = entries_scratch;

        // The row's activity interval over the members' boxes, kept as [`RowActivity`]:
        // infinite contributions are COUNTED, finite ones are summed with compensation, and a
        // member's residual is read as `(sum − own) + c` — never as a naive `act − own` (:
        // three `1e17` implied bounds and three `−16`s read `0` for the fourth member's residual
        // and fixed pilot87's PGPR09 at 0). After an accepted tightening the member's old
        // contribution is retired and its new one added as two exact products (`retighten`) —
        // never the carry's `act += a·(new − old)`, whose difference is what cancelled.
        let mut act = RowActivity::of::<LAYER>(w, entries);
        // The MIP mode's rounding allowance needs what the row sums: every member's largest
        // finite bound magnitude times `|a|`, a bound on either side's summed magnitude that
        // tightening inside this visit cannot exceed. Only read for integer members.
        let mag = if w.int_col.is_empty() {
            0.0
        } else {
            entries
                .iter()
                .map(|&(k, b)| {
                    let (l, u) = (w.eff_lower::<LAYER>(k), w.eff_upper::<LAYER>(k));
                    let fin = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
                    b.abs() * fin(l).max(fin(u))
                })
                .sum::<f64>()
        };

        for &(j, a) in entries {
            let (cl, cu) = (w.eff_lower::<LAYER>(j), w.eff_upper::<LAYER>(j));
            let (rest_min, rest_max) = act.residual(a, cl, cu);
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
            // How far each derived bound can be from the true one, for an integer member (the
            // MIP mode): the side it came from, what that side summed, and the division.
            let allow = if w.is_int(j) {
                let (side_lo, side_hi) = if a > 0.0 {
                    (w.row_lower[i], w.row_upper[i])
                } else {
                    (w.row_upper[i], w.row_lower[i])
                };
                (
                    int_allowance(w.int_feas_tol, side_lo, mag, a, imp_lo),
                    int_allowance(w.int_feas_tol, side_hi, mag, a, imp_hi),
                )
            } else {
                (0.0, 0.0)
            };
            let before = (w.eff_lower::<LAYER>(j), w.eff_upper::<LAYER>(j));
            // with the layer on, every derived bound is recorded BESIDE the model (with the
            // row that implies it), and only a side whose model bound is already finite is also
            // materialized — a tightening cannot change a column's boxed-ness, while turning an
            // infinite side finite is exactly the materialization that manufactures the boxes
            // the box-geometry measurement found. The width bar is SUBSUMED:
            // no infinite side is ever seated at derivation time, so the bar has nothing to bar.
            if LAYER {
                // Lone-infinite: the layer may record a bound for the member that is the row's
                // one unbounded contributor on a side (`residual_deps` retires it), where the
                // carry's residual above reads `±∞`. Layer only — the seat below stays the
                // carry's, so the model geometry is unchanged.
                let (note_lo, note_hi) = if w.impl_lone_inf {
                    let (d_min, d_max) = act.residual_deps(a, cl, cu);
                    let (mut lo_n, mut hi_n) = (f64::NEG_INFINITY, f64::INFINITY);
                    if a > 0.0 {
                        if w.row_lower[i].is_finite() && d_max.is_finite() {
                            lo_n = (w.row_lower[i] - d_max) / a;
                        }
                        if w.row_upper[i].is_finite() && d_min.is_finite() {
                            hi_n = (w.row_upper[i] - d_min) / a;
                        }
                    } else {
                        if w.row_upper[i].is_finite() && d_min.is_finite() {
                            lo_n = (w.row_upper[i] - d_min) / a;
                        }
                        if w.row_lower[i].is_finite() && d_max.is_finite() {
                            hi_n = (w.row_lower[i] - d_max) / a;
                        }
                    }
                    (lo_n.max(imp_lo), hi_n.min(imp_hi))
                } else {
                    (imp_lo, imp_hi)
                };
                // The note may come from the lone-infinite residual, so its allowance is taken
                // on its own value rather than on the seated bound's.
                let note_allow = if w.is_int(j) {
                    let (side_lo, side_hi) = if a > 0.0 {
                        (w.row_lower[i], w.row_upper[i])
                    } else {
                        (w.row_upper[i], w.row_lower[i])
                    };
                    (
                        int_allowance(w.int_feas_tol, side_lo, mag, a, note_lo),
                        int_allowance(w.int_feas_tol, side_hi, mag, a, note_hi),
                    )
                } else {
                    (0.0, 0.0)
                };
                w.note_implied(j, note_lo, note_hi, note_allow, i);
                let lo_seat = if !w.impl_shield || w.col_lower[j].is_finite() {
                    imp_lo
                } else {
                    f64::NEG_INFINITY
                };
                let hi_seat = if !w.impl_shield || w.col_upper[j].is_finite() {
                    imp_hi
                } else {
                    f64::INFINITY
                };
                match tighten_col(w, j, lo_seat, hi_seat, allow) {
                    BoundChange::Infeasible => return BoundChange::Infeasible,
                    _ => {
                        let (nl, nu) = (w.eff_lower::<LAYER>(j), w.eff_upper::<LAYER>(j));
                        // The effective box can close even while the model box stays wide —
                        // that is a genuine infeasibility the model-only check cannot see. Judged
                        // at the primal-feasibility tolerance: closing by less than that is
                        // slop the simplex would accept, and the fixed-column rule below collapses
                        // it rather than calling it a proof.
                        if nl > nu + PRIMAL_FEAS_TOL {
                            return BoundChange::Infeasible;
                        }
                        if nl != before.0 || nu != before.1 {
                            act.retighten(a, before, (nl, nu));
                            any = BoundChange::Tightened;
                            *structural |= is_structural(before, (nl, nu));
                        }
                    }
                }
                continue;
            }
            // suppress materializing an implied bound that would turn an INFINITE side of
            // this column finite while leaving a box wider than the bar — redundant for the solver
            // (implied by the rows), harmful at the BoundFlip handoff (the greenbea injection).
            // Suppression here, at derivation time, means no downstream reduction can have used
            // the bound. Bounds tightening an already-finite side are untouched.
            if let Some(bar) = implied_width_bar {
                if before.1 == f64::INFINITY && imp_hi.is_finite() {
                    let new_lo = w.col_lower[j].max(imp_lo);
                    if imp_hi - new_lo > bar {
                        imp_hi = f64::INFINITY;
                    }
                }
                if before.0 == f64::NEG_INFINITY && imp_lo.is_finite() {
                    let new_hi = w.col_upper[j].min(imp_hi);
                    if new_hi - imp_lo > bar {
                        imp_lo = f64::NEG_INFINITY;
                    }
                }
            }
            match tighten_col(w, j, imp_lo, imp_hi, allow) {
                BoundChange::Infeasible => return BoundChange::Infeasible,
                BoundChange::Tightened => {
                    let after = (w.col_lower[j], w.col_upper[j]);
                    act.retighten(a, before, after);
                    any = BoundChange::Tightened;
                    *structural |= is_structural(before, after);
                }
                BoundChange::Unchanged => {}
            }
        }
    }
    any
}

/// Find the first live equality row at or after `start` admitting a fill-bounded substitution
/// and eliminate one variable through it. Generalises the doubleton (2-nonzero) case
/// to the **aggregator / free-column** case (longer equality rows). Returns:
/// - `Ok(Some((step, row)))` — substituted one variable; log entry + the row it used (the
///   caller's resume cursor).
/// - `Ok(None)` — no qualifying row at or after `start`; no-op.
/// - `Err(())` — substitution proved infeasibility.
///
/// For an equality `a_p·x_p + Σ_k b_k·x_k = rhs`, eliminating the pivot `x_p`:
///   `x_p = rhs/a_p − Σ_k (b_k/a_p)·x_k  =  intercept − Σ_k sub_coeff_k·x_k`
///
/// Every other row containing `x_p` with coefficient `c`:
/// - row bounds shifted by `−c·intercept` (constant folded out),
/// - each dep `x_k`'s coefficient updated by `−c·sub_coeff_k` (fill-in).
///
/// Objective: `obj_offset += c_p·intercept`, `col_obj[k] −= c_p·sub_coeff_k`.
///
/// ## Pivot choice and the two correctness regimes
///
/// **Doubleton (`L == 2`)** — pick the larger-`|coeff|` column as the pivot. The
/// pivot's box `[lo_p, hi_p]` becomes a single-variable bound on the lone dep
/// (`tighten_col`), so a *bounded* pivot is fine: no constraint is lost.
///
/// **Aggregator (`L ≥ 3`)** — the pivot's box would become a *coupling* linear
/// constraint over several deps, which we cannot fold into a column bound. So we
/// only substitute a pivot that is **free or implied-free** (its explicit box is
/// already implied by the deps through the equality, hence redundant). Dropping a
/// redundant box loses nothing; the substitution stays exactly reversible with no
/// extra row. This mirrors HiGHS's aggregator, which substitutes free / implied-
/// free columns.
///
/// ## Fill guard ([`SUBSTITUTION_FILL_CAP`])
///
/// Folding `x_p` out densifies the remaining matrix: each other row gains the deps it does not
/// already carry. That fill lands in the LU factors (the dominant per-pivot cost), so a smaller
/// model is not always a faster one. We compute the *exact* net new nonzeros the fold would create
/// and skip the substitution past the cap. Among stability-admissible pivots we pick the
/// **minimum-fill** one (threshold-Markowitz on the column). `start`: scan rows `start..m` only —
/// the multi-substitution drain resumes at the last substituted row instead of rescanning from 0
/// (the accidental quadratic); rows behind the cursor made newly eligible by cancellation are
/// caught by the next outer fixpoint pass. On an acceptance the substituted row index is returned
/// beside the step so the caller can resume. `entries_scratch` is the caller-owned live-entry
/// buffer (was a per-candidate allocation).
// Folding `x_p` out densifies the remaining matrix: each other row gains the
// deps it does not already carry. Reduction count ≠ wall win — that fill lands in
// the LU factors (the dominant per-pivot cost) and is exactly why presolve
// regressed `ganges`. We compute the *exact* net new nonzeros the fold would
// create and skip the substitution past the cap. Among stability-admissible
// pivots we pick the **minimum-fill** one (threshold-Markowitz on the column).
// `start`: scan rows `start..m` only — the multi-substitution drain resumes at the last
// substituted row instead of rescanning from 0 (the accidental quadratic); rows behind the
// cursor made newly eligible by cancellation are caught by the next outer fixpoint pass. On an
// acceptance the substituted row index is returned beside the step so the caller can resume.
// `entries_scratch` is the caller-owned live-entry buffer (was a per-candidate allocation).
fn reduce_one_substitution(
    w: &mut Working,
    m: usize,
    aggregator: bool,
    fill: FillRules,
    start: usize,
    entries_scratch: &mut Vec<(usize, f64)>,
    errs_scratch: &mut Vec<f64>,
) -> Result<Option<(Reduction, usize)>, ()> {
    // Doubletons always; longer equality rows only when the aggregator is opted in.
    let max_len = if aggregator { usize::MAX } else { 2 };
    // sizing counters, folded into the thread-local once per call so the scan loop below
    // carries no `RefCell` traffic. Compiled out entirely without `presolve-profile`.
    #[cfg(feature = "presolve-profile")]
    let (mut n_scanned, mut n_eq) = (0u64, 0u64);
    #[cfg(feature = "presolve-profile")]
    macro_rules! fold_counts {
        () => {
            pprof::counts(|c| {
                c.rows_scanned += n_scanned;
                c.eq_rows += n_eq;
            })
        };
    }
    #[cfg(not(feature = "presolve-profile"))]
    macro_rules! fold_counts {
        () => {};
    }
    for i in start..m {
        #[cfg(feature = "presolve-profile")]
        {
            n_scanned += 1;
        }
        if !w.row_alive[i] || w.row_nnz[i] < 2 || w.row_nnz[i] > max_len {
            continue;
        }
        if (w.row_upper[i] - w.row_lower[i]).abs() > EQ_TOL {
            continue;
        }
        #[cfg(feature = "presolve-profile")]
        {
            n_eq += 1;
        }
        let rhs = w.row_lower[i];

        // Read live entries from the CSR row index (into the reused scratch — no allocation).
        entries_scratch.clear();
        errs_scratch.clear();
        for (&(j, a), &e) in w.row_entries[i].iter().zip(&w.row_err[i]) {
            if w.cols[j].is_some() {
                entries_scratch.push((j, a));
                errs_scratch.push(e);
            }
        }
        let entries: &[(usize, f64)] = entries_scratch;
        let errs: &[f64] = errs_scratch;
        if entries.len() < 2 || entries.len() != w.row_nnz[i] {
            continue; // stale nnz count; will be corrected by the next pass
        }

        // Stability floor on the row: never pivot on a coefficient much smaller than the row's
        // largest (threshold Markowitz) — unless it clears the same bar on its column
        // (`column_admits_pivot`, asked per candidate).
        let max_abs = entries.iter().fold(0.0f64, |m, &(_, a)| m.max(a.abs()));
        let stability_floor = (SUBST_PIVOT_THRESHOLD * max_abs).max(PIVOT_TOL);

        // **Memo census (measurement only).** `pivot_is_implied_free_rowlocal` decides essentially
        // every candidate on the measured cells (`rowlocal_calls ≈ cands`), and it reads only row
        // `i`: the row's live entries and coefficients, its members' boxes, and its RHS. So a row
        // that admitted no pivot admits none again until one of those moves, and the whole
        // candidate walk is repeatable work. This counts how often that would hold — it changes
        // nothing, it only measures whether the memo is worth building. A FINGERPRINT rather than
        // maintained stamps on purpose: it reads the same state the decision reads, so it cannot
        // miss an invalidation site the way hand-placed stamps can. One exception: the column half
        // of the stability bar (`column_admits_pivot`) reads each candidate column's live entries,
        // which the fingerprint does not cover, so the census may count as repeatable a row whose
        // candidate a column change would now admit.
        #[cfg(feature = "presolve-profile")]
        let _fp = pprof::row_memo_fingerprint(w, i, entries);
        #[cfg(feature = "presolve-profile")]
        pprof::memo_visit(i, _fp, entries.len());
        // The per-row "did any candidate consult the layer certificate" flag, cleared
        // before the walk and read by `memo_dry` — a consulted row is not soundly memoable.
        #[cfg(feature = "presolve-profile")]
        pprof::row_layer_flag_reset();

        // Pick the pivot column: the stability-admissible candidate whose
        // substitution adds the fewest net nonzeros (and clears the cap).
        #[cfg(feature = "presolve-profile")]
        let _t2 = std::time::Instant::now();
        let chosen = choose_substitution_pivot(w, i, entries, errs, stability_floor, fill);
        #[cfg(feature = "presolve-profile")]
        pprof::add("e2-choose", _t2.elapsed());
        let Some((elim_j, elim_a, net_fill, keep_row)) = chosen else {
            #[cfg(feature = "presolve-profile")]
            pprof::memo_dry(i, _fp);
            continue; // no admissible pivot for this row — try the next
        };
        #[cfg(feature = "presolve-profile")]
        pprof::memo_clear(i);
        #[cfg(feature = "presolve-profile")]
        let _t3 = std::time::Instant::now();
        // an exempt doubleton may legitimately exceed the matrix-wide cap.
        debug_assert!(
            net_fill <= fill.cap || (fill.doubleton_uncapped && entries.len() == 2),
            "accepted substitution violates the fill cap without an exemption"
        );

        let intercept = rhs / elim_a;
        // Running error bounds of what this substitution computes (see `ERR_ZERO_FACTOR`): the
        // pivot's own bound, the intercept's, and one per dep's `sub_coeff = b_k/a_p`.
        let e_pivot = errs[entries
            .iter()
            .position(|&(j, _)| j == elim_j)
            .expect("the pivot is one of the live entries")];
        let quotient_err = |num_err: f64, q: f64| -> f64 {
            (num_err + q.abs() * e_pivot) / elim_a.abs() + UNIT_ROUNDOFF * q.abs()
        };
        let e_intercept = quotient_err(w.rhs_err[i], intercept);
        // Deps: every other live entry of the equality row, with sub_coeff = b_k/a_p.
        let deps: Vec<(usize, f64)> = entries
            .iter()
            .filter(|&&(j, _)| j != elim_j)
            .map(|&(j, b)| (j, b / elim_a))
            .collect();
        let dep_errs: Vec<f64> = entries
            .iter()
            .zip(errs)
            .filter(|&(&(j, _), _)| j != elim_j)
            .map(|(&(_, b), &e_b)| quotient_err(e_b, b / elim_a))
            .collect();
        // substitution trace — the name-level diff against the field's substitution set
        // needs each accepted substitution by index. Compiled out without `presolve-profile`;
        // with it, printed only when `EINHEIT_PRESOLVE_TRACE` is set (read once).
        #[cfg(feature = "presolve-profile")]
        pprof::trace_substitution(i, elim_j, elim_a, &deps, entries.len(), net_fill);

        // Doubleton: the pivot's box `[lo_p, hi_p]` folds into a bound on the lone
        // dep (`x_p = intercept − sub_coeff·x_dep`). Aggregator pivots are
        // implied-free, so their box is redundant and needs no fold (the check in
        // `choose_substitution_pivot` guarantees it). Propagate before mutating.
        if deps.len() == 1 {
            let (dep_j, sub_coeff) = deps[0];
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
                // An integer dep's bound is widened before rounding, as for a row bound: the
                // pivot's bound is the side, `intercept` what it summed, `sub_coeff` the divisor.
                let allow = if w.is_int(dep_j) {
                    let side =
                        |b: f64| int_allowance(w.int_feas_tol, b, intercept.abs(), sub_coeff, 0.0);
                    let (for_lo, for_hi) = if sub_coeff > 0.0 {
                        (hi_e, lo_e)
                    } else {
                        (lo_e, hi_e)
                    };
                    (
                        side(for_lo) + INT_ROUNDING_REL * imp_lo.abs(),
                        side(for_hi) + INT_ROUNDING_REL * imp_hi.abs(),
                    )
                } else {
                    (0.0, 0.0)
                };
                if tighten_col(w, dep_j, imp_lo, imp_hi, allow) == BoundChange::Infeasible {
                    fold_counts!();
                    return Err(());
                }
            }
        }

        // Adjust the objective: c_p·x_p → c_p·intercept + Σ_k (−c_p·sub_coeff_k)·x_k.
        let c_elim = w.col_obj[elim_j];
        w.obj_offset += c_elim * intercept;
        for (&(dep_j, sub_coeff), &e_sub) in deps.iter().zip(&dep_errs) {
            w.transfer_cost(dep_j, elim_j, sub_coeff, e_sub);
        }

        // Fold elim_j out of all other live rows. Clone to avoid borrow conflict.
        let elim_col_rows: Vec<(usize, f64)> =
            w.cols[elim_j].as_ref().expect("elim_j is live").to_vec();

        for (row_i, c) in elim_col_rows {
            if !w.row_alive[row_i] || row_i == i {
                continue;
            }

            // Remove elim_j from row_i's CSR entry and decrement nnz. This is also where the
            // pivot column's death (`cols[elim_j] = None`, below) is accounted for: the live rows
            // holding it are exactly the ones this loop walks. Its error bound is read first — it
            // is the `c` every product below carries.
            let e_c = w.remove_row_col(row_i, elim_j);
            w.row_nnz[row_i] -= 1;
            w.dirty_row(row_i);

            // Shift row bounds by the constant c·intercept.
            let constant = c * intercept;
            if w.row_lower[row_i].is_finite() {
                w.row_lower[row_i] -= constant;
            }
            if w.row_upper[row_i].is_finite() {
                w.row_upper[row_i] -= constant;
            }
            let side = |b: f64| if b.is_finite() { b.abs() } else { 0.0 };
            w.rhs_err[row_i] += c.abs() * e_intercept
                + intercept.abs() * e_c
                + UNIT_ROUNDOFF
                    * (constant.abs() + side(w.row_lower[row_i]).max(side(w.row_upper[row_i])));

            // Fold every dep into row_i with delta_k = −c·sub_coeff_k.
            for (&(dep_j, sub_coeff), &e_sub) in deps.iter().zip(&dep_errs) {
                let delta = -(c * sub_coeff);
                if delta.abs() < FILL_TOL {
                    continue;
                }
                let e_delta = c.abs() * e_sub + sub_coeff.abs() * e_c + UNIT_ROUNDOFF * delta.abs();
                fold_dep_into_row(w, row_i, dep_j, delta, e_delta);
            }
        }

        if keep_row {
            // The row stays as the bound the pivot's box puts on the deps:
            // `rhs − a·hi_p ≤ Σ b_k x_k ≤ rhs − a·lo_p` for `a > 0`, the sides swapped for `a < 0`.
            let (lo_p, hi_p) = (w.col_lower[elim_j], w.col_upper[elim_j]);
            let side = |bound: f64| rhs - elim_a * bound;
            let (from_lo, from_hi) = (side(lo_p), side(hi_p));
            let (new_lo, new_hi) = if elim_a > 0.0 {
                (from_hi, from_lo)
            } else {
                (from_lo, from_hi)
            };
            let new_lo = if new_lo.is_nan() {
                f64::NEG_INFINITY
            } else {
                new_lo
            };
            let new_hi = if new_hi.is_nan() {
                f64::INFINITY
            } else {
                new_hi
            };
            let e_c = w.remove_row_col(i, elim_j);
            w.row_nnz[i] -= 1;
            w.row_lower[i] = new_lo;
            w.row_upper[i] = new_hi;
            let mag = |b: f64| if b.is_finite() { b.abs() } else { 0.0 };
            w.rhs_err[i] += e_c * mag(lo_p).max(mag(hi_p))
                + UNIT_ROUNDOFF * (mag(new_lo).max(mag(new_hi)) + mag(rhs));
            w.dirty_row(i);
            w.bump_row_type_gen();
            w.cols[elim_j] = None;
            if !new_lo.is_finite() && !new_hi.is_finite() {
                for &(dep_j, _) in &deps {
                    if let Some(ce) = w.cols[dep_j].as_mut() {
                        ce.retain(|&(r, _)| r != i);
                    }
                }
                drop_row(w, i);
            }
        } else {
            // Remove each dep's entry for the equality row from its column store.
            for &(dep_j, _) in &deps {
                if let Some(ce) = w.cols[dep_j].as_mut() {
                    ce.retain(|&(r, _)| r != i);
                }
            }

            // Drop the equality row and the eliminated column.
            drop_row(w, i);
            w.cols[elim_j] = None;
        }

        #[cfg(feature = "presolve-profile")]
        pprof::add("e3-apply", _t3.elapsed());
        #[cfg(feature = "presolve-profile")]
        let _t4 = std::time::Instant::now();
        #[cfg(feature = "presolve-profile")]
        let rows = w.singleton_dirty.len() as u64;
        w.refresh_singletons();
        #[cfg(feature = "presolve-profile")]
        {
            pprof::add("e4-refresh", _t4.elapsed());
            pprof::counts(|c| {
                c.accepted += 1;
                c.refresh_calls += 1;
                c.refresh_rows += rows;
            });
        }
        fold_counts!();

        return Ok(Some((
            Reduction::Substituted {
                orig_col: elim_j,
                intercept,
                deps,
            },
            i,
        )));
    }
    fold_counts!();
    Ok(None)
}

/// Add `delta` (error bound `e_delta`) to dep column `dep_j`'s coefficient in row `row_i`,
/// maintaining the CSR row index, the CSC column store, `row_nnz`, and the running error bound. A
/// coefficient that cancels to within its own error bound (or below the absolute `FILL_TOL`) is
/// removed — the dep drops out of the row; a dep absent from the row is appended (the fill the
/// guard accounts for) unless the fill is itself inside its bound.
///
/// The bound is the whole test — see [`ERR_ZERO_FACTOR`]: a sum that lands inside it is round-off
/// left by an exact cancellation, and keeping it as a coefficient is what turned Mészáros `iprob`
/// from `Infeasible` into `Optimal`.
fn fold_dep_into_row(w: &mut Working, row_i: usize, dep_j: usize, delta: f64, e_delta: f64) {
    let pos = w.row_entries[row_i]
        .iter()
        .position(|&(col, _)| col == dep_j);
    if let Some(p) = pos {
        // Both branches below rewrite `row_entries[row_i]` — a removal, or a coefficient (which
        // the singleton cache stores).
        w.dirty_row(row_i);
        let new_coeff = w.row_entries[row_i][p].1 + delta;
        let e_new = w.row_err[row_i][p] + e_delta + UNIT_ROUNDOFF * new_coeff.abs();
        if new_coeff.abs() < FILL_TOL || new_coeff.abs() <= ERR_ZERO_FACTOR * e_new {
            // sizing: a drop the absolute floor alone would NOT have made — the differential
            // against the carry, and what the ladder identity sweep reads.
            #[cfg(feature = "presolve-profile")]
            if new_coeff.abs() >= FILL_TOL {
                pprof::counts(|c| c.err_cancel_drops += 1);
                pprof::trace_zero("cancel", row_i, dep_j, new_coeff, e_new);
            }
            // Cancellation: dep_j drops out of this row.
            w.row_entries[row_i].remove(p);
            w.row_err[row_i].remove(p);
            w.row_nnz[row_i] -= 1;
            if let Some(ce) = w.cols[dep_j].as_mut() {
                ce.retain(|&(r, _)| r != row_i);
            }
        } else {
            w.row_entries[row_i][p].1 = new_coeff;
            w.row_err[row_i][p] = e_new;
            if let Some(ce) = w.cols[dep_j].as_mut() {
                for (r, v) in ce.iter_mut() {
                    if *r == row_i {
                        *v = new_coeff;
                        break;
                    }
                }
            }
        }
    } else if delta.abs() > ERR_ZERO_FACTOR * e_delta {
        // dep_j is new in row_i -- add it (fill).
        w.dirty_row(row_i);
        w.row_entries[row_i].push((dep_j, delta));
        w.row_err[row_i].push(e_delta);
        w.row_nnz[row_i] += 1;
        if let Some(ce) = w.cols[dep_j].as_mut() {
            ce.push((row_i, delta));
        }
    } else {
        // A fresh entry inside its own error bound is not written. The caller already screened
        // `delta` against the absolute floor; the row is untouched, so nothing is dirtied.
        #[cfg(feature = "presolve-profile")]
        {
            pprof::counts(|c| c.err_fill_skips += 1);
            pprof::trace_zero("fill", row_i, dep_j, delta, e_delta);
        }
    }
}

/// The one pivot magnitude at which an integer column of equality row `i` can be substituted out
/// without losing integrality, or `None` if no integer pivot can be. `errs` holds the running
/// error bound of each entry's coefficient ([`Working::row_err`]).
///
/// Substituting pivot `p` writes it as `rhs/a_p − Σ_k (b_k/a_p)·x_k`, an integral combination of
/// integers when every member is integer and every `b_k/a_p` and `rhs/a_p` is an integer
/// (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §4.5). A ratio `b_k/a_p` with
/// `|b_k| < |a_p|` lies strictly between −1 and 1, so only a pivot of the row's least magnitude
/// can qualify, and every such pivot qualifies or fails together: the test runs once per row.
/// Each ratio is judged with the error bound its operands carry ([`is_integral`]), so a
/// right-hand side that folding has left unable to tell `k` from `k + ½` is refused.
fn integral_pivot_magnitude(
    w: &Working,
    i: usize,
    entries: &[(usize, f64)],
    errs: &[f64],
) -> Option<f64> {
    let (least, e_least) =
        entries
            .iter()
            .zip(errs)
            .fold((f64::INFINITY, 0.0), |(m, e), (&(_, b), &e_b)| {
                if b.abs() < m { (b.abs(), e_b) } else { (m, e) }
            });
    // A quotient's error bound: the numerator's, plus the divisor's scaled by the quotient, over
    // the divisor.
    let ratio_err = |r: f64, e_num: f64| (e_num + r.abs() * e_least) / least;
    let all_integral = entries.iter().zip(errs).all(|(&(k, b), &e_b)| {
        let r = b / least;
        w.is_int(k) && is_integral(r, ratio_err(r, e_b))
    });
    let r = w.row_lower[i] / least;
    (all_integral && is_integral(r, ratio_err(r, w.rhs_err[i]))).then_some(least)
}

/// Whether `r`, a ratio of model numbers whose running error bound is `err`, is known to be an
/// integer: it lies within the division's own rounding plus `err` of one, and `err` is below
/// [`INTEGRAL_ERR_MAX`], so the true ratio is integral to well within any integrality tolerance.
/// An operand whose error can hide a fractional part is refused, not rounded.
///
/// The error cap also bounds the magnitude. Every running bound carries at least its operands'
/// conversion error, `2⁻⁵³·|r|`, so a ratio beyond about `9e6` is refused, far below `2⁵²`, where
/// an `f64` stops resolving a fractional part at all.
fn is_integral(r: f64, err: f64) -> bool {
    err <= INTEGRAL_ERR_MAX
        && (r - r.round()).abs() <= INTEGRAL_RATIO_ULPS * f64::EPSILON * r.abs().max(1.0) + err
}

/// The division's rounding [`is_integral`] allows, in units of `f64::EPSILON · max(1, |r|)`: a
/// correctly rounded quotient of two exact operands is within half a unit of the true one, and the
/// margin covers operands that are themselves a few roundings from their data.
const INTEGRAL_RATIO_ULPS: f64 = 8.0;

/// The largest error bound [`is_integral`] accepts, three orders below the default integrality
/// tolerance: an integral combination built from such ratios stays integral to well within it.
const INTEGRAL_ERR_MAX: f64 = 1e-9;

/// **Simple probing on equations** — the MIP mode's cheap member of the probing family
/// (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §7.2; the "simple probing" of the PaPILO
/// presolve library). Take an equation `Σ a_k·x_k = b` whose members all have finite bounds, and an
/// integer member `x_j` with `u_j − ℓ_j = 1` whose term spans exactly half of the row's activity
/// range, with `b` at the range's midpoint. Then `x_j = ℓ_j` puts every other member at the bound
/// that gives the rest of the row its maximum activity (or minimum, by the sign of `a_j`), and
/// `x_j = u_j` at the opposite one. Each other member is therefore affine in `x_j` over the
/// integer points, `x_k = v_k(ℓ_j) + (v_k(u_j) − v_k(ℓ_j))·(x_j − ℓ_j)`, and is substituted out;
/// the row, now satisfied identically, is dropped. An integer member keeps integral values, since
/// its bounds are integral and `x_j` is an integer.
///
/// The substitution also tightens the LP relaxation (a fractional `x_j` no longer lets the other
/// members move independently), so it is valid for the integer points and not LP-equivalent: it
/// runs in the MIP mode only, and on a model without integer columns it never fires. Every row
/// holding a substituted member loses that entry and gains at most one entry for `x_j`, so the
/// rule never adds nonzeros. Returns how many columns it substituted.
fn simple_probing(w: &mut Working, steps: &mut Vec<Reduction>) -> usize {
    let mut substituted = 0usize;
    for i in 0..w.row_lower.len() {
        if !w.row_alive[i] || w.row_nnz[i] < 2 {
            continue;
        }
        if (w.row_upper[i] - w.row_lower[i]).abs() > EQ_TOL {
            continue;
        }
        let Some((j, a_j)) = probing_pivot(w, i) else {
            continue;
        };
        substituted += probe_row(w, i, j, a_j, steps);
    }
    if substituted > 0 {
        w.refresh_singletons();
    }
    substituted
}

/// The integer member of equation `i` whose term spans half of the row's activity range, with the
/// right-hand side at the range's midpoint (see [`simple_probing`]), and its coefficient; `None`
/// when no member qualifies or some member has an infinite bound.
///
/// Both equalities are judged with their data's error bounds added, against a tolerance no wider
/// than the row's feasibility allowance `feas_tol · max(1, |b|)`. With `D₁ = 2b − L − U` and
/// `D₂ = 2|a_j| − (U − L)`, the substituted members violate the row by at most `(|D₁| + |D₂|) / 2`
/// at either value of `x_j`, so each held within the allowance keeps the substitution exact up to
/// a violation the solver accepts anyway.
fn probing_pivot(w: &Working, i: usize) -> Option<(usize, f64)> {
    let (mut act_lo, mut act_hi) = (0.0f64, 0.0f64);
    // What the activity sums carry from their coefficients' running error bounds, and the
    // magnitude their own rounding scales with.
    let (mut coef_err, mut mag) = (0.0f64, 0.0f64);
    let mut n = 0usize;
    for (&(k, a), &e) in w.row_entries[i].iter().zip(&w.row_err[i]) {
        if w.cols[k].is_none() {
            continue;
        }
        let (lo, hi) = (w.col_lower[k], w.col_upper[k]);
        if !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        act_lo += (a * lo).min(a * hi);
        act_hi += (a * lo).max(a * hi);
        let bound = lo.abs().max(hi.abs());
        coef_err += e * bound;
        mag += a.abs() * bound;
        n += 1;
    }
    let b = w.row_lower[i];
    let range = act_hi - act_lo;
    let scale = act_lo.abs().max(act_hi.abs()).max(1.0);
    let tol = (PROBING_REL_TOL * scale).min(w.int_feas_tol * b.abs().max(1.0));
    // Each of `act_lo`, `act_hi` is within `act_err` of its true value, and `b` within its
    // running bound; `D₁` then within `2·(act_err + rhs_err)`, `D₂`'s range within `2·act_err`.
    let act_err = coef_err + (n as f64) * UNIT_ROUNDOFF * mag;
    let mid_err = 2.0 * (act_err + w.rhs_err[i]);
    if range <= tol || (2.0 * b - act_lo - act_hi).abs() + mid_err > tol {
        return None;
    }
    w.row_entries[i]
        .iter()
        .zip(&w.row_err[i])
        .filter(|&(&(k, _), _)| w.cols[k].is_some())
        .find(|&(&(k, a), &e)| {
            w.is_int(k)
                && w.col_upper[k] - w.col_lower[k] == 1.0
                // The pivot's own coefficient bound enters `2|a_j|` twice, over its unit box.
                && (2.0 * a.abs() - range).abs() + 2.0 * (e + act_err) <= tol
        })
        .map(|(&entry, _)| entry)
}

/// How close, relative to the row's activity magnitude, [`simple_probing`]'s two equalities (the
/// pivot's term against half the range, the right-hand side against the midpoint) must hold, where
/// that is tighter than the row's feasibility allowance.
const PROBING_REL_TOL: f64 = 1e-9;

/// **The lock pin** — the MIP mode's dual aggregation. Take a continuous column `y` whose cost, in
/// minimization form, does not rise as `y` rises (`c_y ≤ 0`), and exactly one live row `r` that can
/// become violated as `y` rises: `a > 0` against a finite upper side, or `a < 0` against a finite
/// lower side. From any optimal point, raise `y` until `r` is tight. Every other row only loosens,
/// and the cost does not rise. `y` stays in its box as long as its upper bound is no tighter than
/// the bound `r` itself implies on `y` with the rest of `r` at its extreme; an infinite bound is the
/// plain case (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §6.4: an implied bound may be
/// replaced by an infinite one). So some optimal point has `r` at that side, and `r` becomes an
/// equation there. The mirror case lowers `y` against its one down-lock when `c_y ≥ 0`. The
/// substitution rules then take the equation.
///
/// The argument moves one continuous column, so it is valid for the integer points and needs no LP
/// duality: it keeps an optimum where the dual pin, which needs a dual kept strictly away from zero,
/// finds nothing to prove. An integer `y` would have to move by an integral amount, so it is not
/// used. Each column's locks are read from the model as it stands, so a row pinned for one column
/// counts as a lock in both directions for every later one. `y`'s own bound must reach `r`'s implied
/// bound up to rounding: one short by more would leave the pinned equation asking `y` past its own
/// bound, and the rules that follow read a box crossed by more than [`PRIMAL_FEAS_TOL`] as a proof
/// that the model is infeasible. Runs in the MIP mode only, and only with the dual pin on, the
/// switch both pins share. Returns how many rows it pinned.
fn pin_by_locks(w: &mut Working, obj_sign: f64) -> usize {
    let mut pinned = 0usize;
    for y in 0..w.cols.len() {
        if w.is_int(y) {
            continue;
        }
        let Some(col) = w.cols[y].as_ref() else {
            continue;
        };
        let c = obj_sign * w.col_obj[y];
        // The rows that can become violated as y rises, and as it falls: the last one of each,
        // with a count that saturates.
        let (mut up, mut up_n, mut down, mut down_n) =
            ((0usize, 0.0f64), 0u8, (0usize, 0.0f64), 0u8);
        for &(r, a) in col {
            if !w.row_alive[r] || a == 0.0 {
                continue;
            }
            let (blocks_up, blocks_down) = if a > 0.0 {
                (w.row_upper[r].is_finite(), w.row_lower[r].is_finite())
            } else {
                (w.row_lower[r].is_finite(), w.row_upper[r].is_finite())
            };
            if blocks_up {
                up = (r, a);
                up_n = up_n.saturating_add(1);
            }
            if blocks_down {
                down = (r, a);
                down_n = down_n.saturating_add(1);
            }
        }
        // Raise y against its one up-lock, or lower it against its one down-lock.
        let target = if c <= 0.0 && up_n == 1 {
            Some((up, true))
        } else if c >= 0.0 && down_n == 1 {
            Some((down, false))
        } else {
            None
        };
        let Some(((r, a), rising)) = target else {
            continue;
        };
        if (w.row_upper[r] - w.row_lower[r]).abs() <= EQ_TOL {
            continue; // already an equation
        }
        // The side y pushes r against: the upper side when a·Δy is positive.
        let upper_side = (a > 0.0) == rising;
        let side = if upper_side {
            w.row_upper[r]
        } else {
            w.row_lower[r]
        };
        // y's own bound in the moving direction must not stop it before r is tight: it must reach
        // the bound r implies on y with the rest of r at the extreme that leaves y the most room.
        let bound = if rising {
            w.col_upper[y]
        } else {
            w.col_lower[y]
        };
        if bound.is_finite() {
            let mut rest = 0.0f64;
            for &(k, b) in &w.row_entries[r] {
                if k == y || w.cols[k].is_none() {
                    continue;
                }
                let (t_lo, t_hi) = term_range(b, w.col_lower[k], w.col_upper[k]);
                // Against the upper side the rest leaves the most room at its least; against the
                // lower side, at its greatest.
                rest += if upper_side { t_lo } else { t_hi };
            }
            if !rest.is_finite() {
                continue; // r implies no bound on y
            }
            let implied = (side - rest) / a;
            let slack = 4.0 * UNIT_ROUNDOFF * implied.abs().max(bound.abs()).max(1.0);
            let short = if rising {
                implied - bound
            } else {
                bound - implied
            };
            if short > slack {
                continue;
            }
        }
        if upper_side {
            w.row_lower[r] = w.row_upper[r];
        } else {
            w.row_upper[r] = w.row_lower[r];
        }
        w.dirty_row(r);
        w.bump_row_type_gen();
        pinned += 1;
    }
    pinned
}

/// **Column singletons out of their equation** — the MIP mode's slack substitution (Achterberg,
/// Bixby, Gu, Rothberg & Weninger 2020, §4.5). A column `x_s` whose one live entry is in the
/// equation `Σ a_k·x_k + a_s·x_s = b` is determined by it, `x_s = (b − Σ a_k·x_k) / a_s`, and is
/// substituted out:
///
/// * its box moves onto the row, which keeps `b − a_s·x_s` for `x_s ∈ [ℓ_s, u_s]` as its range;
/// * its cost moves onto the other members, `c_k −= c_s·a_k/a_s`, and `c_s·b/a_s` onto the
///   objective's constant;
/// * a side the other members' bounds already imply is dropped, so a set-partitioning row
///   `Σ x = 1` whose singleton is a binary becomes the packing row `Σ others ≤ 1`.
///
/// An integer `x_s` qualifies only when the row implies its integrality: every other member is
/// integer, `|a_s|` is the row's least magnitude, and every ratio to it, the right-hand side's
/// included, is integral within its error bound ([`integral_pivot_magnitude`]). Then `x_s` is
/// integral at every integer point of the other members, and the substitution loses none. A
/// continuous `x_s` qualifies when `|a_s|` clears the substitution's stability floor
/// ([`SUBST_PIVOT_STABILITY`] of the row's largest magnitude); a zero-cost one is usually the
/// slack absorption's, which runs first. Runs in the MIP mode only, so a pure LP's reductions are
/// unchanged. Returns how many columns it substituted.
fn substitute_equation_singletons(w: &mut Working, steps: &mut Vec<Reduction>) -> usize {
    let mut substituted = 0usize;
    let mut entries: Vec<(usize, f64)> = Vec::new();
    let mut errs: Vec<f64> = Vec::new();
    for s in 0..w.cols.len() {
        let Some(col) = w.cols[s].as_ref() else {
            continue;
        };
        let mut live = col.iter().filter(|&&(r, a)| w.row_alive[r] && a != 0.0);
        let (Some(&(i, a_s)), None) = (live.next(), live.next()) else {
            continue;
        };
        let b = w.row_lower[i];
        if !b.is_finite() || (w.row_upper[i] - b).abs() > EQ_TOL {
            continue;
        }
        entries.clear();
        errs.clear();
        for (&(k, a), &e) in w.row_entries[i].iter().zip(&w.row_err[i]) {
            if w.cols[k].is_some() {
                entries.push((k, a));
                errs.push(e);
            }
        }
        // A row holding the singleton alone is the singleton-row rule's.
        if entries.len() < 2 {
            continue;
        }
        if w.is_int(s) {
            if integral_pivot_magnitude(w, i, &entries, &errs) != Some(a_s.abs()) {
                continue;
            }
        } else {
            // The substitution's own stability floor: a small `a_s` would scale every folded
            // ratio `a_k/a_s` up with its round-off.
            let max_abs = entries.iter().fold(0.0f64, |m, &(_, a)| m.max(a.abs()));
            if a_s.abs() < (SUBST_PIVOT_STABILITY * max_abs).max(PIVOT_TOL) {
                continue;
            }
        }
        let (l_s, u_s) = (w.col_lower[s], w.col_upper[s]);
        // The rest of the row, `b − a_s·x_s`, ranges over `b − a_s·[ℓ_s, u_s]`.
        let (t_lo, t_hi) = term_range(a_s, l_s, u_s);
        let mut new_lo = if t_hi.is_finite() {
            b - t_hi
        } else {
            f64::NEG_INFINITY
        };
        let mut new_hi = if t_lo.is_finite() {
            b - t_lo
        } else {
            f64::INFINITY
        };
        // Drop a side the other members' own bounds already hold.
        let (mut rest_lo, mut rest_hi) = (0.0f64, 0.0f64);
        for &(k, a) in entries.iter().filter(|&&(k, _)| k != s) {
            let (lo, hi) = term_range(a, w.col_lower[k], w.col_upper[k]);
            rest_lo += lo;
            rest_hi += hi;
        }
        if rest_lo >= new_lo - FIX_TOL {
            new_lo = f64::NEG_INFINITY;
        }
        if rest_hi <= new_hi + FIX_TOL {
            new_hi = f64::INFINITY;
        }
        // Move the cost, and record `x_s = b/a_s − Σ (a_k/a_s)·x_k` for postsolve.
        let c_s = w.col_obj[s];
        let intercept = b / a_s;
        let deps: Vec<(usize, f64)> = entries
            .iter()
            .filter(|&&(k, _)| k != s)
            .map(|&(k, a)| (k, a / a_s))
            .collect();
        if c_s != 0.0 {
            w.obj_offset += c_s * intercept;
            for &(k, r) in &deps {
                w.transfer_cost(k, s, r, UNIT_ROUNDOFF * r.abs());
            }
        }
        steps.push(Reduction::Substituted {
            orig_col: s,
            intercept,
            deps,
        });
        let e_s = w.remove_row_col(i, s);
        w.cols[s] = None;
        w.row_nnz[i] -= 1;
        if new_lo.is_finite() || new_hi.is_finite() {
            // Each finite side is `b − a_s·bound`: the side's own bound, the coefficient's over the
            // bound, and the shift's rounding.
            let bound = l_s.abs().max(if u_s.is_finite() { u_s.abs() } else { 0.0 });
            w.rhs_err[i] += e_s * bound + UNIT_ROUNDOFF * (b.abs() + a_s.abs() * bound);
            w.row_lower[i] = new_lo;
            w.row_upper[i] = new_hi;
            w.dirty_row(i);
            w.bump_row_type_gen();
        } else {
            drop_row(w, i);
        }
        substituted += 1;
    }
    if substituted > 0 {
        w.refresh_singletons();
    }
    substituted
}

/// Substitute every other member of equation `i` out as an affine function of the pivot `x_j`
/// (coefficient `a_j`), then drop the row. Returns how many columns it substituted.
fn probe_row(w: &mut Working, i: usize, j: usize, a_j: f64, steps: &mut Vec<Reduction>) -> usize {
    let members: Vec<(usize, f64)> = w.row_entries[i]
        .iter()
        .filter(|&&(k, _)| k != j && w.cols[k].is_some())
        .copied()
        .collect();
    let n = members.len();
    // At x_j = ℓ_j the rest of the row takes its maximum activity when a_j > 0 (x_j's own term is
    // then at its minimum), and its minimum when a_j < 0.
    let rest_max_at_low = a_j > 0.0;
    let low_j = w.col_lower[j];
    for (k, b) in members {
        let (lo, hi) = (w.col_lower[k], w.col_upper[k]);
        // The member's value at x_j = ℓ_j and at x_j = u_j.
        let at_low = if (b > 0.0) == rest_max_at_low { hi } else { lo };
        let at_high = if at_low == hi { lo } else { hi };
        let slope = at_high - at_low;
        let intercept = at_low - slope * low_j;
        substitute_onto(w, i, k, j, intercept, slope);
        steps.push(Reduction::Substituted {
            orig_col: k,
            intercept,
            deps: vec![(j, -slope)],
        });
    }
    if let Some(ce) = w.cols[j].as_mut() {
        ce.retain(|&(r, _)| r != i);
    }
    drop_row(w, i);
    n
}

/// Replace column `k` by `intercept + slope·x_j` in every live row but `skip` and in the
/// objective, then remove `k` from the model. The row `skip` keeps its entry for `k` until the
/// caller drops the row.
fn substitute_onto(w: &mut Working, skip: usize, k: usize, j: usize, intercept: f64, slope: f64) {
    let c_k = w.col_obj[k];
    w.obj_offset += c_k * intercept;
    w.transfer_cost(j, k, -slope, UNIT_ROUNDOFF * slope.abs());
    let e_intercept = UNIT_ROUNDOFF * intercept.abs();
    let rows: Vec<(usize, f64)> = w.cols[k].take().expect("a live member").to_vec();
    for (r, c) in rows {
        if !w.row_alive[r] {
            continue;
        }
        let e_c = w.remove_row_col(r, k);
        w.row_nnz[r] -= 1;
        w.dirty_row(r);
        if r == skip {
            continue;
        }
        let constant = c * intercept;
        if w.row_lower[r].is_finite() {
            w.row_lower[r] -= constant;
        }
        if w.row_upper[r].is_finite() {
            w.row_upper[r] -= constant;
        }
        let side = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
        w.rhs_err[r] += c.abs() * e_intercept
            + intercept.abs() * e_c
            + UNIT_ROUNDOFF * (constant.abs() + side(w.row_lower[r]).max(side(w.row_upper[r])));
        let delta = c * slope;
        if delta.abs() >= FILL_TOL {
            let e_delta = slope.abs() * e_c + UNIT_ROUNDOFF * delta.abs();
            fold_dep_into_row(w, r, j, delta, e_delta);
        }
    }
    w.bump_row_type_gen();
}

/// Choose the pivot column to eliminate through equality row `i` (live entries
/// `entries` with their coefficients' error bounds `errs`, RHS folded by the caller). Returns `(elim_j, elim_a, net_fill)` for
/// the stability-admissible candidate with the **least** net fill that also clears
/// [`SUBSTITUTION_FILL_CAP`], or `None` if no candidate qualifies.
///
/// `net_fill` is the *exact* count of new nonzeros the fold would create: for each
/// other row the pivot touches, the deps not already present there, summed, minus
/// the `entries.len()` nonzeros the dropped equality row reclaims.
///
/// For a longer equality row (`entries.len() ≥ 3`) only a **free or implied-free**
/// pivot is admissible (see [`reduce_one_substitution`] for why): its explicit box
/// must be redundant given the deps, so dropping it loses no constraint. A
/// doubleton pivot is always admissible (its box folds into the lone dep's bound).
/// An integer pivot is admissible only at [`integral_pivot_magnitude`].
/// Whether `a`, column `j`'s entry in the row being substituted, clears the stability bar on its
/// **column**: `|a| ≥ SUBST_PIVOT_THRESHOLD · |c|` for every live entry `c` of the column (and
/// `|a| ≥ PIVOT_TOL`). The second half of [`SUBST_PIVOT_THRESHOLD`]'s either-line rule, asked only
/// when the row's own bar refused the pivot; the walk stops at the first entry that breaks it.
fn column_admits_pivot(w: &Working, j: usize, a: f64) -> bool {
    let a = a.abs();
    a >= PIVOT_TOL
        && w.cols[j].as_ref().is_some_and(|col| {
            col.iter()
                .all(|&(r, c)| !w.row_alive[r] || SUBST_PIVOT_THRESHOLD * c.abs() <= a)
        })
}

/// Whether column `j` has a variable bound: a live two-entry row whose other column is integer
/// ([`FillRules::keep_row`] leaves such a column, a flow of a fixed-charge network, to the
/// separators that aggregate through its bound).
fn has_variable_bound(w: &Working, j: usize) -> bool {
    let Some(rows) = w.cols[j].as_ref() else {
        return false;
    };
    rows.iter().any(|&(r, _)| {
        w.row_alive[r]
            && w.row_nnz[r] == 2
            && w.row_entries[r]
                .iter()
                .any(|&(k, _)| k != j && w.cols[k].is_some() && w.is_int(k))
    })
}

fn choose_substitution_pivot(
    w: &Working,
    i: usize,
    entries: &[(usize, f64)],
    errs: &[f64],
    stability_floor: f64,
    fill: FillRules,
) -> Option<(usize, f64, isize, bool)> {
    let is_doubleton = entries.len() == 2;
    let reclaimed = entries.len() as isize; // the dropped equality row's nonzeros
    // [`FillRules::keep_row`] applies only where integrality is known (the MIP mode): the kept
    // row has no dual postsolve.
    let keep_allowed = fill.keep_row && !is_doubleton && !w.int_col.is_empty();

    // (pivot, coefficient, net fill, keeps the row)
    let mut best: Option<(usize, f64, isize, bool)> = None;
    // The row's activity over the members' model boxes, built ONCE per row: every candidate's
    // implied-free test reads its own residual off it in O(1) (`RowActivity::residual`), where the
    // carry re-summed the other members per candidate — O(row²) per equality row, 74M terms and
    // 99% of eil33-2's presolve (measured at this sizing). A doubleton never asks; its two terms cost nothing.
    let row_act = RowActivity::of_model(w, entries);
    // Filled at the row's first integer candidate, so a row with none (every row of an LP) pays nothing.
    let mut int_pivot: Option<Option<f64>> = None;
    // sizing: accumulated in locals and folded once at return, so the scan below is unchanged.
    #[cfg(feature = "presolve-profile")]
    let (mut n_cands, mut n_scanned, mut n_rows, mut n_nnz) = (0u64, 0u64, 0u64, 0u64);
    #[cfg(feature = "presolve-profile")]
    let (mut n_rej_stab, mut n_rej_free) = (0u64, 0u64);
    for &(cand_j, cand_a) in entries {
        #[cfg(feature = "presolve-profile")]
        {
            n_cands += 1;
        }
        if cand_a.abs() < stability_floor && !column_admits_pivot(w, cand_j, cand_a) {
            #[cfg(feature = "presolve-profile")]
            {
                n_rej_stab += 1;
            }
            continue;
        }
        // An integer pivot is replaced by `rhs/a − Σ (b_k/a)·x_k`, which an integral point of the
        // reduced model makes integral only when every other member is integer and every
        // coefficient, the right-hand side included, is an integral multiple of the pivot's.
        if w.is_int(cand_j) {
            let least =
                *int_pivot.get_or_insert_with(|| integral_pivot_magnitude(w, i, entries, errs));
            if !least
                .is_some_and(|m| cand_a.abs() <= m * (1.0 + INTEGRAL_RATIO_ULPS * f64::EPSILON))
            {
                continue;
            }
        }
        // Aggregator pivots must be free / implied-free to avoid dropping a
        // coupling bound constraint. Doubleton pivots are always admissible. Under
        // [`FillRules::keep_row`] a continuous pivot that is not implied free keeps the row as its
        // bound instead.
        let mut keep = false;
        if !is_doubleton
            && !pivot_is_implied_free(
                w,
                i,
                cand_j,
                cand_a,
                entries,
                &row_act,
                fill.implied_free_per_side,
            )
        {
            let col_rows = w.cols[cand_j].as_ref().map_or(0, Vec::len);
            // A column with a cost that is not a singleton keeps its own bounds, as in the field:
            // substituting it would move a priced bound into a row.
            if keep_allowed
                && !w.is_int(cand_j)
                && (col_rows == 1 || w.col_obj[cand_j] == 0.0)
                && col_rows <= KEEP_ROW_MAX_COL_ROWS
                && (entries.len() - 1) * col_rows.saturating_sub(1) <= KEEP_ROW_MAX_COL_ROWS * 4
            {
                keep = true;
            } else {
                #[cfg(feature = "presolve-profile")]
                {
                    n_rej_free += 1;
                }
                continue;
            }
        }

        // Exact net fill: deps that would be freshly added to each other row of
        // the pivot column, minus the equality row's reclaimed nonzeros. Track the
        // *per-row* fill too — a substitution can be net-sparsifying yet dump many
        // deps into one row, densifying it (the dense-row LU pathology).
        //
        // The count is unchanged; only how membership is tested moves. The carry asked
        // `row_entries[row_i].iter().any(|col| col == dep_j)` once per *(row, dep)* pair — a linear
        // row walk inside a double loop, `O(rows × deps × row_len)`. Stamping the deps once per
        // candidate and walking each row's entries **once** against the stamp gives
        // `O(rows × (row_len + deps))`, a factor of `deps` off the dominant term. This is the stage
        // the implied-free layer's looser admission buys candidates into (24212 admitted on greenbea, 59 surviving),
        // so its constant is what made that lever unaffordable.
        //
        // `w.cols[col].is_some()` is dropped from the test deliberately, not by oversight: every
        // call site builds `entries` filtered to live columns, so each `dep_j` is live and the
        // conjunct was constant-true. Asserted below in debug rather than argued.
        #[cfg(feature = "presolve-profile")]
        {
            n_scanned += 1;
        }
        let elim_rows = w.cols[cand_j].as_ref().expect("candidate is live");
        let mut scan = w.fill_scan.borrow_mut();
        scan.dep_gen = scan.dep_gen.wrapping_add(1);
        let dep_gen = scan.dep_gen;
        let mut deps_count = 0usize;
        for &(dep_j, _) in entries {
            if dep_j == cand_j {
                continue;
            }
            debug_assert!(
                w.cols[dep_j].is_some(),
                ": entries must be pre-filtered to live columns — dep {dep_j} is dead, so \
                 dropping the is_some() conjunct from the membership test would change the count"
            );
            scan.dep_stamp[dep_j] = dep_gen;
            deps_count += 1;
        }
        let mut added = 0isize;
        let mut row_pathology = false;
        for &(row_i, _) in elim_rows {
            if row_i == i || !w.row_alive[row_i] {
                continue;
            }
            // One walk of the row, counting how many deps it already holds. The per-row stamp makes
            // a repeated column in `row_entries` count once, matching `.any()`'s semantics.
            scan.row_gen = scan.row_gen.wrapping_add(1);
            let row_gen = scan.row_gen;
            #[cfg(feature = "presolve-profile")]
            {
                n_rows += 1;
                n_nnz += w.row_entries[row_i].len() as u64;
            }
            let mut hits = 0usize;
            for &(col, _) in &w.row_entries[row_i] {
                if scan.dep_stamp[col] == dep_gen && scan.seen_stamp[col] != row_gen {
                    scan.seen_stamp[col] = row_gen;
                    hits += 1;
                }
            }
            let row_fill = deps_count - hits;
            added += row_fill as isize;
            if row_fill > fill.max_row_fill {
                row_pathology = true; // would densify a single row — reject
                break;
            }
        }
        drop(scan);
        if row_pathology {
            continue;
        }
        // A kept row reclaims only the pivot's own entry.
        let net_fill = if keep { added - 1 } else { added - reclaimed };
        // doubletons are exempt from the matrix-wide cap when the exemption is on (parity with
        // HiGHS's doubleton-equation reduction — a doubleton adds at most one nonzero per touched
        // row, so only this cap ever rejected one). `net_fill` still feeds the least-fill
        // preference below.
        if net_fill > fill.cap && !(is_doubleton && fill.doubleton_uncapped) {
            continue;
        }
        if keep && (net_fill > KEEP_ROW_FILL || (net_fill > 0 && has_variable_bound(w, cand_j))) {
            continue;
        }
        // Prefer a row that leaves, then least fill; break ties toward the larger pivot (more
        // stable).
        let better = match best {
            None => true,
            Some((_, best_a, best_fill, best_keep)) => {
                (best_keep && !keep)
                    || (best_keep == keep
                        && (net_fill < best_fill
                            || (net_fill == best_fill && cand_a.abs() > best_a.abs())))
            }
        };
        if better {
            best = Some((cand_j, cand_a, net_fill, keep));
        }
    }
    #[cfg(feature = "presolve-profile")]
    pprof::counts(|c| {
        c.cands += n_cands;
        c.cands_scanned += n_scanned;
        c.fillscan_rows += n_rows;
        c.fillscan_nnz += n_nnz;
        c.rej_stability += n_rej_stab;
        c.rej_implfree += n_rej_free;
    });
    best
}

/// Is `x_p` (column `cand_j`, equality coefficient `cand_a`) free or **implied
/// free** through equality row `i`? I.e. are its explicit bounds `[lo_p, hi_p]`
/// already implied by the deps' boxes, so dropping the box loses no constraint?
///
/// From `cand_a·x_p + Σ_k b_k·x_k = rhs`, the deps' boxes imply
/// `x_p ∈ [(rhs − act_max)/cand_a, (rhs − act_min)/cand_a]` (orientation by the
/// sign of `cand_a`), where `[act_min, act_max]` is the deps' activity interval.
/// `x_p` is implied-free when that implied interval lies inside `[lo_p, hi_p]`.
fn pivot_is_implied_free(
    w: &Working,
    i: usize,
    cand_j: usize,
    cand_a: f64,
    entries: &[(usize, f64)],
    row_act: &RowActivity,
    per_side: bool,
) -> bool {
    let (lo_p, hi_p) = (w.col_lower[cand_j], w.col_upper[cand_j]);
    if lo_p == f64::NEG_INFINITY && hi_p == f64::INFINITY {
        #[cfg(feature = "presolve-profile")]
        pprof::counts(|c| c.lf_free += 1);
        return true; // genuinely free
    }

    // The per-side form, the same approach as HiGHS (each side's implied bound is checked
    // separately): a side is implied when the explicit bound is infinite (nothing to lose)
    // OR the separately-maintained implied bound is at least as tight (the explicit bound is
    // redundant). The implied bounds are the best over **every** row the column appears in, not
    // just the pivot row — which is the admissibility our row-local derivation below cannot
    // reach, and the measured 122-row greenbea gap.
    // Both are consequences of LIVE rows (`Working::forget_implied_from`), so the pivot's box is
    // genuinely redundant and the substitution drops no constraint.
    if w.impl_layer {
        // **Certify at use.** The layer's word is a screen, never the proof: a stored bound was
        // derived from its source row's form at some earlier pass, and the row may since have
        // been rewritten by a substitution (the column the bound came through may have left it)
        // while the entry survived — `forget_implied_from` fires on row death, not on mutation.
        // Dropping the pivot's box is an equivalence only if the system that REMAINS implies it,
        // so each finite side is re-derived here from its source row's live members with their
        // model boxes, and refused when the row no longer carries it. Every admission is then an
        // equivalence of the current system, whatever later happens to the certifying row.
        // Whether the CERTIFICATE was consulted is what decides whether this row may be
        // memoed — `layer_side_certified` reads another row, which no row-local key can see move.
        // The screen short-circuits `&&`, so the certificate runs only when the screen passes;
        // that is the same condition, read without changing the expression's behaviour.
        #[cfg(feature = "presolve-profile")]
        let consulted = (lo_p != f64::NEG_INFINITY && w.impl_col_lower[cand_j] >= lo_p - FIX_TOL)
            || (hi_p != f64::INFINITY && w.impl_col_upper[cand_j] <= hi_p + FIX_TOL);
        let lower_implied = lo_p == f64::NEG_INFINITY
            || (w.impl_col_lower[cand_j] >= lo_p - FIX_TOL
                && layer_side_certified(w, cand_j, w.impl_src_lower[cand_j], lo_p, true));
        let upper_implied = hi_p == f64::INFINITY
            || (w.impl_col_upper[cand_j] <= hi_p + FIX_TOL
                && layer_side_certified(w, cand_j, w.impl_src_upper[cand_j], hi_p, false));
        let layer_ok = lower_implied && upper_implied;
        #[cfg(feature = "presolve-profile")]
        {
            if consulted {
                pprof::counts(|c| c.lf_certified += 1);
                pprof::note_row_consulted_layer();
            } else {
                pprof::counts(|c| c.lf_screen_only += 1);
            }
            if layer_ok {
                pprof::counts(|c| c.lf_layer_admitted += 1);
            }
        }
        #[cfg(feature = "presolve-profile")]
        if !layer_ok && std::env::var_os("EINHEIT_IMPLFREE_TRACE").is_some() && cand_a < 0.0 {
            eprintln!(
                "layer-trace: row {i} cand {cand_j} box=[{lo_p},{hi_p}] impl=[{},{}] src=[{},{}] lower_implied={lower_implied} upper_implied={upper_implied} cert_lo={} cert_hi={} shield={}",
                w.impl_col_lower[cand_j],
                w.impl_col_upper[cand_j],
                w.impl_src_lower[cand_j] as i64,
                w.impl_src_upper[cand_j] as i64,
                layer_side_certified(w, cand_j, w.impl_src_lower[cand_j], lo_p, true),
                layer_side_certified(w, cand_j, w.impl_src_upper[cand_j], hi_p, false),
                w.impl_shield
            );
        }
        // The UNION of the two tests, not a replacement. Both are independently sound, and
        // neither dominates: the layer sees every row but is only as fresh as the last
        // propagation pass, while the row-local derivation is computed against the state at
        // substitution time and can be tighter on a column the pass has since bounded further.
        // (HiGHS needs no such fallback because it maintains its implied bounds incrementally.)
        // Short-circuiting on `layer_ok` also makes the common case CHEAPER than the carry — the
        // O(row) re-derivation only runs on candidates the layer cannot settle.
        let admitted = layer_ok
            || pivot_is_implied_free_rowlocal(w, i, cand_j, cand_a, entries, row_act, per_side);
        // Non-vacuity counter (`stats` only, and the whole re-derivation scan compiles out with
        // it): how many pivots the layer form admits that the row-local derivation below would
        // have rejected. This is the arm that proves the lever FIRED — expected > 0 on the
        // equality-rich greenbea and 0 on the equality-free 80bau3b.
        #[cfg(feature = "stats")]
        if layer_ok
            && !pivot_is_implied_free_rowlocal(w, i, cand_j, cand_a, entries, row_act, per_side)
        {
            admit_probe::bump();
        }
        return admitted;
    }
    pivot_is_implied_free_rowlocal(w, i, cand_j, cand_a, entries, row_act, per_side)
}

/// Is column `j`'s explicit `lower` / upper bound **certified redundant** — finite, matched or
/// beaten by the layer's implied bound, and that implication re-derived now from its source row's
/// live members with their model boxes ([`layer_side_certified`])? Layer only; `false` off it.
fn side_redundant(w: &Working, j: usize, lower: bool) -> bool {
    if !w.impl_layer {
        return false;
    }
    if lower {
        let lo = w.col_lower[j];
        lo.is_finite()
            && w.impl_col_lower[j] >= lo - FIX_TOL
            && layer_side_certified(w, j, w.impl_src_lower[j], lo, true)
    } else {
        let hi = w.col_upper[j];
        hi.is_finite()
            && w.impl_col_upper[j] <= hi + FIX_TOL
            && layer_side_certified(w, j, w.impl_src_upper[j], hi, false)
    }
}

/// Does row `k`, **as it stands now**, imply `x_j ≥ bound` (`lower`) / `x_j ≤ bound` (`!lower`)
/// from the model boxes of its other live members? The layer's certificate for one side of a
/// pivot's box, re-derived at the moment of use (see [`pivot_is_implied_free`]). `false` when the
/// layer never sourced the side, the row is gone, or the column no longer appears in it — the
/// caller then falls through to the row-local derivation on the pivot row.
fn layer_side_certified(w: &Working, j: usize, k: usize, bound: f64, lower: bool) -> bool {
    if k == usize::MAX || !w.row_alive[k] {
        return false;
    }
    // The column's coefficient in row `k`, read off the column (short) rather than the row
    // (possibly thousands long: eil33-2's 32 rows carry 4516 columns each).
    let Some(entries) = w.cols[j].as_ref() else {
        return false;
    };
    let Some(&(_, a_j)) = entries.iter().find(|&&(r, _)| r == k) else {
        return false; // the column left the row: the certificate is void
    };
    if a_j == 0.0 {
        return false;
    }
    // The row's activity over its live members' model boxes — cached per generation, so a row
    // is summed once however many of its columns certify from it — with `j`'s own contribution
    // retired by the compensated residual.
    let act = w.row_activity_model(k);
    let (rest_min, rest_max) = act.residual_deps(a_j, w.col_lower[j], w.col_upper[j]);
    let (lk, uk) = (w.row_lower[k], w.row_upper[k]);
    // `a_j·x_j = row − rest`: the side's implied bound needs the matching row end and the opposite
    // residual end both finite; an infinite pair is "nothing derivable", never a NaN.
    let derive = |row_end: f64, rest_end: f64| -> Option<f64> {
        (row_end.is_finite() && rest_end.is_finite()).then(|| (row_end - rest_end) / a_j)
    };
    let implied = if lower == (a_j > 0.0) {
        derive(lk, rest_max)
    } else {
        derive(uk, rest_min)
    };
    match implied {
        Some(b) if lower => b >= bound - FIX_TOL,
        Some(b) => b <= bound + FIX_TOL,
        None => false,
    }
}

/// non-vacuity counter for the implied-free layer — measurement only, fully gated.
#[cfg(feature = "stats")]
mod admit_probe {
    use std::cell::Cell;
    thread_local! {
        static ADMITS: Cell<u64> = const { Cell::new(0) };
    }
    pub(super) fn bump() {
        ADMITS.with(|c| c.set(c.get() + 1));
    }
    pub(super) fn reset() {
        ADMITS.with(|c| c.set(0));
    }
    pub(super) fn get() -> u64 {
        ADMITS.with(Cell::get)
    }
}

/// The **row-local** implied-free derivation: the implied box comes from the pivot row's own deps
/// alone, so a pivot whose box is implied by some *other* row is invisible to it.
// The carry's **row-local** implied-free derivation: the implied box comes from the pivot row's
// own deps alone, so a pivot whose box is implied by some *other* row is invisible to it.
fn pivot_is_implied_free_rowlocal(
    w: &Working,
    i: usize,
    cand_j: usize,
    cand_a: f64,
    entries: &[(usize, f64)],
    row_act: &RowActivity,
    per_side: bool,
) -> bool {
    let (lo_p, hi_p) = (w.col_lower[cand_j], w.col_upper[cand_j]);
    if lo_p == f64::NEG_INFINITY && hi_p == f64::INFINITY {
        return true; // genuinely free
    }

    // sizing: once O(row_len) per candidate; now O(1) — the residual off the row's activity.
    #[cfg(feature = "presolve-profile")]
    {
        let len = entries.len() as u64;
        pprof::counts(|c| {
            c.rowlocal_calls += 1;
            c.rowlocal_nnz += len;
        });
    }
    #[cfg(not(feature = "presolve-profile"))]
    let _ = entries;

    // Deps' activity interval [act_min, act_max] from their model boxes = the row's activity with
    // the candidate's own contribution retired (compensated); an infinite dep box (any end
    // unbounded once the candidate is out) ends the test at once.
    let (act_min, act_max) = row_act.residual_deps(cand_a, lo_p, hi_p);
    let both_finite = act_min.is_finite() && act_max.is_finite();
    if !per_side && !both_finite {
        #[cfg(feature = "presolve-profile")]
        pprof::counts(|c| c.rowlocal_rej_inf += 1);
        return false; // unbounded deps can't imply a finite box
    }

    // `rhs` is finite (an equality row) and each activity end is finite or a signed infinity,
    // so an infinite end maps to a signed infinite implied bound and never to a NaN — which is
    // exactly the per-side reading: an implied `−∞` lower bound is admissible only against an
    // explicit `−∞`, an implied `+∞` upper only against an explicit `+∞`.
    let rhs = w.row_lower[i];
    let (imp_lo, imp_hi) = if cand_a > 0.0 {
        ((rhs - act_max) / cand_a, (rhs - act_min) / cand_a)
    } else {
        ((rhs - act_min) / cand_a, (rhs - act_max) / cand_a)
    };
    // Implied box must be no looser than the explicit box (allow a tolerance).
    let admitted = imp_lo >= lo_p - FIX_TOL && imp_hi <= hi_p + FIX_TOL;
    #[cfg(feature = "presolve-profile")]
    if !admitted && std::env::var_os("EINHEIT_IMPLFREE_TRACE").is_some() && cand_a < 0.0 {
        eprintln!(
            "implfree-trace: row {i} cand {cand_j} a={cand_a} box=[{lo_p},{hi_p}] rhs={rhs} act=[{act_min},{act_max}] imp=[{imp_lo},{imp_hi}] per_side={per_side} layer={}",
            w.impl_layer
        );
    }
    if admitted && !both_finite {
        // the per-side form admitted a pivot the two-sided carry refused — the lever's
        // firing observable (`PresolveStats::per_side_pivots`). Counted per admitted candidate,
        // on the admitted path only.
        w.per_side_pivots.set(w.per_side_pivots.get() + 1);
    }
    admitted
}

/// Reusable scratch for the implied row-dual layer, allocated once per `run_default_impl` and
/// reused across fixpoint passes so a multi-pass reduction pays no repeated allocation. Left empty
/// — and never touched — when the rule is off.
// Reusable scratch for the implied row-dual layer, allocated once per `run_default_impl` and
// reused across fixpoint passes so a multi-pass reduction pays no repeated allocation. Left
// empty — and never touched — when the lever is off.
#[derive(Default)]
struct DualPinScratch {
    /// **The per-column infinite-contribution counts, cached across sweeps.**
    ///
    /// The dual row's activity sums are provably always exactly zero — `y_lo ∈ {0, −∞}` and
    /// `y_hi ∈ {0, +∞}` by construction, so every finite contribution is `a·0 = 0` and the whole
    /// `O(nnz)` accumulation's only output is these two integers per column. They depend on the
    /// row TYPE and the sign of `a`, nothing else:
    ///
    /// * `t_min` is infinite when `a > 0 && row_upper[i]` is finite, or `a < 0 && row_lower[i]` is;
    /// * `t_max` is infinite when `a > 0 && row_lower[i]` is finite, or `a < 0 && row_upper[i]` is.
    ///
    /// Bound propagation never writes a row bound, so a whole pass of tightening cannot move them —
    /// which is why they are keyed on [`Working::row_type_gen`] and not on the activity generation.
    /// Stamped with the generation they were built under; rebuilt on a miss, instead of on every
    /// pass.
    // Bound propagation never writes a row bound, so a whole pass of tightening cannot move them
    // — which is why they are keyed on [`Working::row_type_gen`] and not on the activity
    // generation. Stamped with the generation they were built under; rebuilt on a miss, which is
    // exactly the cost the carry paid unconditionally.
    inf_min: Vec<u32>,
    inf_max: Vec<u32>,
    inf_gen: u64,
    /// The row dual's **model** box, from the row type alone (the same sign-restriction structure
    /// HiGHS keeps): a `≥` row's dual is non-negative, a `≤` row's non-positive, an
    /// equality's or a ranged row's unrestricted. This is the sign restriction the conversion
    /// proves is *already implied*.
    y_lo: Vec<f64>,
    y_hi: Vec<f64>,
    /// The **implied** row-dual bounds propagated from the dual rows (the same layer HiGHS keeps).
    /// `±inf` = nothing derived.
    impl_lo: Vec<f64>,
    impl_hi: Vec<f64>,
    /// The column whose dual row produced each side's current implied bound — that row's
    /// **witness** (`usize::MAX` = none). The witness is not bookkeeping: it is the variable that
    /// makes a single pin harmless, and [`pins_are_independent`] needs it by name.
    wit_lo: Vec<usize>,
    wit_hi: Vec<usize>,
    /// Candidate pins `(row, witness, at_lower)` before the independence filter.
    cand: Vec<(usize, usize, bool)>,
    /// Selection working sets: rows admitted so far, and the witness columns they spent.
    taken_row: Vec<bool>,
    taken_wit: Vec<bool>,
}

/// **Implied equations** — the same test HiGHS runs, applied as an in-place row rewrite. Returns
/// how many rows were converted.
///
/// If the implied lower bound on a row's dual is **strictly** positive then, by complementary
/// slackness, that row is tight at its lower bound in every optimal solution — it *is* an equation,
/// and rewriting `row_upper := row_lower` preserves the optimal set. Symmetrically for a strictly
/// negative implied upper bound at `row_upper`. Nothing is removed, so **postsolve needs no record**
/// (HiGHS says the same in place: "postsolve will not know about this conversion").
///
/// This is the door into 80bau3b, which has **zero** equality rows on input (2227 `G` + 35 `L`) and
/// is therefore completely inert to our equality-gated substitution. The
/// conversion manufactures the equations the
/// doubleton and aggregator rules then consume — the same order HiGHS gets its 143 doubleton and
/// 176 aggregator rows there in, on a model with no equalities to start from.
///
/// **The derivation.** For each column `j` the dual constraint is `Σ_i a_ij·y_i ≤ c_j` when `x_j`
/// has no upper bound (its reduced cost cannot be negative) and `≥ c_j` when it has no lower bound;
/// a boxed column restricts nothing and is skipped. Bounding every term but one over the row-dual
/// box then bounds the remaining `y_r`. On 80bau3b the witnesses are two-nonzero columns with
/// negative cost and no upper bound: `c_j = −0.3`, `a_rj = −1` in the demand row and `+1` in another
/// `≥` row whose dual is non-negative, giving `−y_r ≤ −0.3`, i.e. `y_r ≥ 0.3 > 0`.
///
/// **Conservative by construction.** The dual row is formed only from a column side that is
/// literally infinite in the working model. HiGHS also admits a side whose *implied* bound is
/// strictly tighter than the model's, which it can do because it never
/// materializes; we do, so that form would need the separate implied-column layer (`ImpliedLayer`)
/// and its source-retirement to stay non-circular. Admitting fewer dual rows only ever
/// derives fewer bounds — it cannot make a conversion wrong.
///
/// **Exposure to state — this is where the rule shipped a WRONG ANSWER, and what now guards it.**
/// The reasoning is complementary slackness at an optimal primal-dual pair, so it presumes one
/// exists. On an **unbounded** model the dual is empty and every derived bound is vacuous. The
/// first build guarded only the *wrong-status* shape (unbounded → pinned-infeasible) and the
/// hazard turned out to be the *wrong-number* shape: two mutually blocking pins collapsed an
/// unbounded model onto a point and returned `Optimal 0.0`, which is strictly worse because
/// nothing about it looks wrong. A randomized differential found eight such cases in 20 000 small
/// LPs, across every branch of the derivation.
///
/// **Correctness rests on [`pins_are_independent`], and only on it.** A single pin provably cannot
/// remove unboundedness, so restricting the admitted set to pins with independent witnesses
/// restores that per-pin argument for the whole set. The empty-implied-dual-box screen is a cheap
/// *early refusal* and is **provably redundant given the filter** — the compensation argument
/// covers any witness-independent set, screen or no screen, and 20 000 differential trials with the
/// screen removed found nothing. It is kept because it refuses earlier and cheaper, and it must not
/// be described as a correctness guard: someone would eventually delete the filter and keep the
/// screen, which is the one combination that does not hold (an interlock need not announce itself
/// as a contradiction — see the gate's consistent-box arm).
///
/// [`run_default`]'s re-reduce-on-`Infeasible` fallback is a **narrower backstop than it looks**:
/// it only sees infeasibility that PRESOLVE proves. A pin-induced infeasibility discovered by the
/// simplex downstream walks straight past it, which is how three of those eight cases reported
/// `Infeasible` on an unbounded model with the fallback never running.
/// Derive the **implied row-dual box** — `impl_lo`/`impl_hi` per row with the witness column that
/// produced each side — from every column whose own box makes its dual row one-sided, over the
/// row-type box (`y_lo`/`y_hi`) of the other terms. The derivation half of the dual pin
/// ([`convert_dual_pin`]), shared with the dominated-column rule ([`fix_dominated_columns`]):
/// every bound it records is a **necessary** condition on any dual-feasible `y`, read off one
/// column's dual constraint with the row-type box on the rest, and no derived bound ever feeds
/// another (the anti-circularity note inside).
fn derive_row_dual_box(w: &Working, s: &mut DualPinScratch, obj_sign: f64) {
    let m = w.row_lower.len();
    let n = w.cols.len();
    s.y_lo.clear();
    s.y_hi.clear();
    s.impl_lo.clear();
    s.impl_hi.clear();
    s.impl_lo.resize(m, f64::NEG_INFINITY);
    s.impl_hi.resize(m, f64::INFINITY);
    s.wit_lo.clear();
    s.wit_hi.clear();
    s.wit_lo.resize(m, usize::MAX);
    s.wit_hi.resize(m, usize::MAX);
    // The selection sets are per-SWEEP, and cross-pass independence still holds — with no
    // cross-pass bookkeeping — for a reason worth stating because it is invisible in the code.
    // A row pinned in an earlier pass is an EQUALITY by this one, so its dual is unrestricted
    // (`y_lo = -inf`, `y_hi = +inf`) and it contributes an infinite term to BOTH activity sums.
    // Any column touching it therefore already carries one infinity from that row alone; to be a
    // witness for some other row `r` the column needs `n_inf <= 1` with the single infinity AT
    // `r`, so a column touching a previously-pinned row is rejected as a dual row outright.
    // **A witness can never appear in an already-pinned row**, which is exactly the independence
    // condition, extended across passes for free.
    //
    // This is also why the pin count recovers over the fixpoint: a candidate rejected in pass 1
    // for conflicting with an admitted pin is re-offered in pass 2 against a fresh set, and its
    // former rival is no longer a candidate (it is an equality now). Single-pass reasoning
    // therefore under-predicts the total, which is the difference between an offline replication's
    // 61 and the binary's 74 on 80bau3b — both correct, about different things.
    s.cand.clear();
    s.taken_row.clear();
    s.taken_wit.clear();
    s.taken_row.resize(m, false);
    s.taken_wit.resize(n, false);

    // The row dual's model box from the row type, as in HiGHS. A row with no upper bound
    // (`a·x ≥ l`) has `y ≥ 0`; with no lower bound (`a·x ≤ u`) has `y ≤ 0`; an equality or a ranged
    // row is unrestricted; a free row's dual is pinned to 0 by both.
    s.y_lo.extend(w.row_upper.iter().map(|&hi| {
        if hi == f64::INFINITY {
            0.0
        } else {
            f64::NEG_INFINITY
        }
    }));
    s.y_hi.extend(w.row_lower.iter().map(|&lo| {
        if lo == f64::NEG_INFINITY {
            0.0
        } else {
            f64::INFINITY
        }
    }));

    // **The counts, built once per row-type generation instead of per sweep.** The accumulation
    // they replace was `O(nnz)` and produced nothing else: the sums are exactly zero by the
    // invariant below, so only these two integers per column ever mattered. Bound propagation does
    // not write row bounds, so the pin's two sweeps in a pass — and every sweep in a pass that
    // reduces nothing — share one build.
    if s.inf_gen != w.row_type_gen.get() || s.inf_min.len() != n {
        s.inf_min.clear();
        s.inf_max.clear();
        s.inf_min.resize(n, 0);
        s.inf_max.resize(n, 0);
        for j in 0..n {
            let Some(entries) = w.cols[j].as_ref() else {
                continue;
            };
            let (mut a_min, mut a_max) = (0u32, 0u32);
            for &(i, a) in entries {
                if !w.row_alive[i] || a == 0.0 {
                    continue;
                }
                // `t_min`/`t_max` infinite is a statement about the ROW TYPE and the sign of `a`:
                // `y_lo[i]` is `−∞` exactly when `row_upper[i]` is finite, `y_hi[i]` is `+∞`
                // exactly when `row_lower[i]` is finite.
                let (lo_inf, hi_inf) = (w.row_upper[i].is_finite(), w.row_lower[i].is_finite());
                if if a > 0.0 { lo_inf } else { hi_inf } {
                    a_min += 1;
                }
                if if a > 0.0 { hi_inf } else { lo_inf } {
                    a_max += 1;
                }
            }
            s.inf_min[j] = a_min;
            s.inf_max[j] = a_max;
        }
        s.inf_gen = w.row_type_gen.get();
        #[cfg(feature = "presolve-profile")]
        pprof::counts(|c| c.dp_count_rebuilds += 1);
    } else {
        #[cfg(feature = "presolve-profile")]
        pprof::counts(|c| c.dp_count_reuses += 1);
    }

    for j in 0..n {
        let Some(entries) = w.cols[j].as_ref() else {
            continue;
        };
        // The MIP mode: an integer column's dual constraint does not bound the duals of the LP left
        // when the integers are fixed at an optimum, so only continuous columns give dual rows
        // (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §7.5). Always false outside the mode.
        if w.is_int(j) {
            continue;
        }
        // The dual row `Σ_i a_ij·y_i ∈ [dr_lo, dr_hi]`, from the column's own box.
        // `obj_sign` normalizes a MAXIMIZATION model to the minimization form the dual signs
        // below assume (`max c'x` ≡ `min (−c)'x`). Every other presolve rule is sense-agnostic —
        // bound propagation, singleton rows and substitution never read the objective's DIRECTION
        // — so this is the first rule that must know, and getting it wrong on a `Sense::Maximize`
        // model would invert every conclusion into a wrong answer rather than a missed reduction.
        let cost = obj_sign * w.col_obj[j];
        // A **certified-redundant** explicit bound is read as absent (the same reading the
        // field gives a strictly implied primal bound): the rows imply it, so the model without
        // it is equivalent, and in that model the column's reduced cost carries the sign
        // constraint of a one-sided column. Under the layer only — `side_redundant` re-derives
        // the implication from the source row's live members with their model boxes at this
        // moment, the same certificate the implied-free admission takes.
        let lower_absent =
            w.col_lower[j] == f64::NEG_INFINITY || (w.impl_layer && side_redundant(w, j, true));
        let upper_absent =
            w.col_upper[j] == f64::INFINITY || (w.impl_layer && side_redundant(w, j, false));
        let dr_lo = if lower_absent {
            cost
        } else {
            f64::NEG_INFINITY
        };
        let dr_hi = if upper_absent { cost } else { f64::INFINITY };
        if dr_lo == f64::NEG_INFINITY && dr_hi == f64::INFINITY {
            continue; // a boxed column restricts no dual row
        }

        // Activity bounds of the dual row over the row-dual box, with infinite-contribution
        // counts so a single infinite term can still be the one we solve for.
        //
        // **Anti-circularity — and it covers exactly ONE of the two feedback channels here.**
        //
        // *Bound channel (closed).* These sums read `y_lo`/`y_hi` — the row-type box — and NEVER
        // the derived `impl_lo`/`impl_hi`. That gives the same closure HiGHS's own
        // original-value residual-sum bookkeeping holds: no derived
        // bound is ever an input to deriving another, within a sweep or across them (the arrays
        // are cleared at every sweep and have a single consumer, and the accumulation is a
        // monotone max/min per side). So a bound cannot end up justified by itself through a
        // chain.
        //
        // *Model channel (OPEN by construction, and this is not a defect).* A pin rewrites
        // `row_upper := row_lower`, which changes that row's TYPE, which changes `y_lo`/`y_hi` on
        // the NEXT sweep — a pinned row's dual becomes unrestricted. So pin decisions do influence
        // later derivations. That is sound for a different reason than the bound channel: each pin
        // is a discrete, irreversible model change carrying its own complementary-slackness
        // argument against the model as it stood, and it preserves that model's optimal set, so a
        // later sweep reasons about an equivalent problem. What protects a marginal pin is the
        // strict `> DUAL_FEAS_TOL` test, not any damping of the bound channel.
        //
        // Stating this as one line ("derived bounds never feed back") is too strong and invites
        // the conclusion that no feedback exists at all. Two channels, two arguments.
        // The sums are exactly `0` by the invariant below, so they are written as such rather
        // than accumulated; the counts come from the cache built above. This is the whole of the
        // `O(nnz)` walk this rule used to pay twice a pass.
        let (sum_min, sum_max) = (0.0f64, 0.0f64);
        let (n_inf_min, n_inf_max) = (s.inf_min[j] as usize, s.inf_max[j] as usize);
        debug_assert!(
            {
                let (mut dm, mut dx) = (0usize, 0usize);
                for &(i, a) in entries {
                    if !w.row_alive[i] || a == 0.0 {
                        continue;
                    }
                    let (t_min, t_max) = if a > 0.0 {
                        (a * s.y_lo[i], a * s.y_hi[i])
                    } else {
                        (a * s.y_hi[i], a * s.y_lo[i])
                    };
                    if !t_min.is_finite() {
                        dm += 1;
                    }
                    if !t_max.is_finite() {
                        dx += 1;
                    }
                }
                (dm, dx) == (n_inf_min, n_inf_max)
            },
            "cached infinite-contribution counts disagree with the recompute on column {j} — a \
             row-type change went un-stamped, and the pin set would move silently"
        );
        // **Invariant the unbounded guard depends on: these sums are always exactly ZERO** — and
        // with it, the derivation has NO floating-point accumulation path at all. Each derived
        // bound is exactly `c_j / a_rj`, one correctly-rounded division, never a running sum, so a
        // whole class of accumulation attack does not exist here. The machinery below looks like
        // it could accumulate; it cannot, and that is a property to preserve deliberately.
        // `y_lo[i] ∈ {0, −∞}` and `y_hi[i] ∈ {0, +∞}` by construction — the row-type box is the
        // only input — so every FINITE contribution is `a·0 = 0` and only the infinite ones are
        // counted. Two consequences, both load-bearing for [`pins_are_independent`]:
        //
        //   * the derived bound is always `b = c_j / a_rj`, so the pin condition `b > 0` forces
        //     `c_j < 0` (at-lower; mirrored at-upper) **unconditionally** rather than typically —
        //     which is exactly the term that makes the compensated ray `d + θ·e_w` improve the
        //     objective, so the release-valve argument needs no case analysis;
        //   * a finite contribution requires that row's `y` bound to BE zero, which happens
        //     exactly for `a > 0` in a `≥` row and `a < 0` in a `≤` row — i.e. every other row the
        //     witness touches is one that raising the witness only relaxes.
        //
        // Feeding derived bounds into these sums would break BOTH (nonzero residuals, and `y`
        // bounds that are neither 0 nor infinite), so the anti-circularity rule above is not only
        // about circularity — it is what keeps the unbounded guard's proof valid.
        //
        // The same usability test HiGHS applies: a side is usable only when the dual row is
        // bounded on it and at most ONE contribution to the opposing activity is infinite.
        let use_hi = dr_hi.is_finite() && n_inf_min <= 1;
        let use_lo = dr_lo.is_finite() && n_inf_max <= 1;
        if !use_hi && !use_lo {
            continue;
        }

        for &(r, a) in entries {
            if !w.row_alive[r] || a == 0.0 {
                continue;
            }
            let (t_min, t_max) = if a > 0.0 {
                (a * s.y_lo[r], a * s.y_hi[r])
            } else {
                (a * s.y_hi[r], a * s.y_lo[r])
            };
            // `a·y_r ≤ dr_hi − (min of the other terms)`
            if use_hi {
                let residual = if t_min.is_finite() {
                    (n_inf_min == 0).then_some(sum_min - t_min)
                } else {
                    (n_inf_min == 1).then_some(sum_min)
                };
                if let Some(res) = residual {
                    record_row_dual_bound(s, r, j, (dr_hi - res) / a, a > 0.0);
                }
            }
            // `a·y_r ≥ dr_lo − (max of the other terms)`
            if use_lo {
                let residual = if t_max.is_finite() {
                    (n_inf_max == 0).then_some(sum_max - t_max)
                } else {
                    (n_inf_max == 1).then_some(sum_max)
                };
                if let Some(res) = residual {
                    record_row_dual_bound(s, r, j, (dr_lo - res) / a, a < 0.0);
                }
            }
        }
    }
}

fn convert_dual_pin(w: &mut Working, s: &mut DualPinScratch, obj_sign: f64) -> u32 {
    let m = w.row_lower.len();
    // Split the sweep from everything after it. The fusion the dual-pin cost issue proposes moves
    // ONLY the sweep into an existing matrix walk; if the sweep is not where the time is, the
    // fusion buys nothing and the cost is in `side_redundant`'s per-column row reads or the two
    // O(m) screens instead. Nobody had separated them.
    derive_row_dual_box(w, s, obj_sign);

    // **Screen: an EMPTY implied dual box refuses the whole sweep.** The bounds above are derived
    // over a RELAXATION of the dual (only necessary conditions), so if any row's implied box —
    // intersected with the sign restriction its row type imposes — is empty, the relaxation is
    // empty, hence the true dual is empty, hence NO optimal primal-dual pair exists and every pin
    // this sweep could make is vacuous. Cheap, and it catches the interlock below before the
    // structural test has to. It is a screen and not a proof: an interlock need not announce
    // itself as a contradiction, which is why the filter afterwards is the load-bearing guard.
    for i in 0..m {
        if !w.row_alive[i] {
            continue;
        }
        let lo = s.impl_lo[i].max(s.y_lo[i]);
        let hi = s.impl_hi[i].min(s.y_hi[i]);
        if lo > hi + DUAL_FEAS_TOL {
            return 0;
        }
    }

    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] == 0 {
            continue;
        }
        let (lo, hi) = (w.row_lower[i], w.row_upper[i]);
        if (hi - lo).abs() <= EQ_TOL {
            continue; // already an equality
        }
        // Strictly one-signed row dual ⟹ tight at that side in every optimal solution.
        if lo.is_finite() && s.impl_lo[i] > DUAL_FEAS_TOL && s.wit_lo[i] != usize::MAX {
            s.cand.push((i, s.wit_lo[i], true));
        } else if hi.is_finite() && s.impl_hi[i] < -DUAL_FEAS_TOL && s.wit_hi[i] != usize::MAX {
            s.cand.push((i, s.wit_hi[i], false));
        }
    }

    // **Selection order is a free choice, and it decides the whole prize.** The independence
    // condition below holds for ANY admitted set, so among the valid sets we should take the one
    // downstream can actually consume — and only a row that is (or becomes) a DOUBLETON is ever
    // substituted, since a longer pinned row needs a row-local implied-free pivot it does not
    // have. Taking candidates in row order discards exactly the short rows that pay: on 80bau3b
    // that is the difference between 9 reduced rows and ZERO, at an identical pin count. Sorted
    // by (row length, row index) so the choice is deterministic as well as productive.
    s.cand.sort_by_key(|&(i, _, _)| (w.row_entries[i].len(), i));

    let mut converted = 0u32;
    for k in 0..s.cand.len() {
        let (i, wit, at_lower) = s.cand[k];
        if !pins_are_independent(w, s, i, wit) {
            continue;
        }
        if at_lower {
            w.row_upper[i] = w.row_lower[i];
            w.bump_row_type_gen();
        } else {
            w.row_lower[i] = w.row_upper[i];
            w.bump_row_type_gen();
        }
        s.taken_row[i] = true;
        s.taken_wit[wit] = true;
        converted += 1;
    }
    converted
}

/// **The guard that keeps a pin set from destroying unboundedness.** Admit `row` (witness `wit`)
/// only if no already-admitted pin shares a row with it through a witness.
///
/// A single pin can never remove unboundedness, and the witness is why. The witness column is by
/// construction unbounded in exactly the direction its pinned row blocks, and every OTHER row it
/// appears in is *growth-safe* — a `≥` row with a positive coefficient or a `≤` row with a negative
/// one — because anything else contributes a second infinite term to the dual-row activity and the
/// `n_inf ≤ 1` test rejects the column outright. So the witness is a **release valve**: given any
/// ray `d` of the honest model, `d' = d + θ·e_w` with `θ = (a_r·d)/|a_rw| ≥ 0` cancels the pinned
/// row's activity change, stays feasible in every other row because `w` only grows, and improves
/// the objective further because `c_w < 0`. `d'` is still a ray, so the pinned model is still
/// unbounded.
///
/// That argument needs each row's compensation to be **independent**. It breaks exactly when two
/// pinned rows each contain the other's witness: the valves block each other, the compensations
/// have no simultaneous solution, and the pins can collapse an unbounded model onto a point —
/// which is a WRONG ANSWER (`Optimal 0.0` on an unbounded LP), not a lost reduction. Requiring the
/// witnesses to be independent across the admitted set restores the per-row argument.
///
/// Cost is one pass over the candidate's row support and its witness's column support.
fn pins_are_independent(w: &Working, s: &DualPinScratch, row: usize, wit: usize) -> bool {
    // This row must not contain a witness already spent by another admitted pin.
    if w.row_entries[row]
        .iter()
        .any(|&(j, _)| j != wit && w.cols[j].is_some() && s.taken_wit[j])
    {
        return false;
    }
    // …and this row's own witness must not appear in any already-admitted row.
    match w.cols[wit].as_ref() {
        Some(entries) => !entries
            .iter()
            .any(|&(i, _)| i != row && w.row_alive[i] && s.taken_row[i]),
        None => false,
    }
}

/// Record a derived bound on row `r`'s dual: an **upper** bound when `upper` is set, else a lower.
///
/// One guard, as in HiGHS: a bound so large that `|b|·DUAL_BOUND_TINY` exceeds the dual
/// tolerance is round-off rather than information — exactly the shape that would fake a strict sign.
/// HiGHS's *second* guard, its `1000×` margin on its own dual-feasibility tolerance, is deliberately not
/// adopted; the argument sits with the constant it replaced.
fn record_row_dual_bound(s: &mut DualPinScratch, r: usize, j: usize, bound: f64, upper: bool) {
    if !bound.is_finite() || bound.abs() * DUAL_BOUND_TINY > DUAL_FEAS_TOL {
        return;
    }
    // Plain monotone max/min — no margin, hence order-invariant. See the note on the deleted
    // `DUAL_BOUND_MARGIN` above.
    if upper {
        if bound < s.impl_hi[r] {
            s.impl_hi[r] = bound;
            s.wit_hi[r] = j;
        }
    } else if bound > s.impl_lo[r] {
        s.impl_lo[r] = bound;
        s.wit_lo[r] = j;
    }
}

/// **Dominated columns** — fix a column whose reduced cost cannot be negative (or cannot be
/// positive) over the implied row-dual box at the bound that sign favours. Achterberg, Bixby,
/// Gu, Rothberg & Weninger (2020) §4.4 / §6.4 and Andersen & Andersen (1995): with
/// `d_j(y) = c_j − Σ_i a_ij·y_i` and `Y` the box every dual-feasible `y` lies in, `d_j ≥ 0` on
/// all of `Y` means an optimal solution exists with `x_j` at its **lower** bound — the argument
/// is the dual of the model with `x_j` fixed: its optimal `y′` lies in `Y` (the box is built
/// from constraints that model keeps), so `d_j(y′) ≥ 0` completes a dual-feasible point of the
/// original model at the same objective. Symmetrically `d_j ≤ 0` fixes at the upper bound. A
/// favoured bound that is infinite is the objective's unboundedness along the column, which the
/// simplex reports; presolve leaves such a column alone. The box is
/// [`derive_row_dual_box`]'s: per row the tightest bound any one-sided column's dual constraint
/// implies with the row-type box on its other terms, and its **witness**. Two rules keep the
/// argument honest across a sweep:
///
/// * **A column never reads a bound it witnessed itself.** `p ≥ 0` with cost 1 in an equality
///   row pins `y ≤ 1`; on that bound `p`'s own reduced cost `1 − y` would read non-negative and
///   every such singleton would fix itself at zero. On the witness's own test the side falls
///   back to the row-type box.
/// * **A fixed column's bounds retire with it.** Fixing `j` removes its dual constraint from the
///   model, so any bound `j` witnessed stops being a consequence of the model that remains and
///   is dropped before the next column is judged.
///
/// Sequential, one column at a time, each fix preserving the optimal value of the model as it
/// stands — the same discipline as every other reduction here. Weak domination (`≥ −tol`) is the
/// test, HiGHS's too; the tolerance is [`DUAL_FEAS_TOL`]. Returns how many columns were fixed.
///
/// This is the pass whose absence kept showing up when comparing presolve reductions: dominated
/// columns can be thousands on a node relaxation, and fixing them turns many rows into singletons
/// and unlocks further substitutions.
// This is the pass whose absence the field's rule logs kept naming: 7654 columns on
// neos-1582420's node LP (whose fixing turns 7656 rows into singletons — HiGHS's 2139 rows
// against a 9550-row carry at the same pivot count), 835 on maros-r7 after the per-side
// substitutions, 602 on atrato ahead of the 959 substitutions it unlocks, 478 on dfl001.
fn fix_dominated_columns(
    w: &mut Working,
    s: &mut DualPinScratch,
    obj_sign: f64,
    steps: &mut Vec<Reduction>,
) -> u32 {
    derive_row_dual_box(w, s, obj_sign);
    let n = w.cols.len();
    let mut fixed = 0u32;
    for j in 0..n {
        let decision = {
            let Some(entries) = w.cols[j].as_ref() else {
                continue;
            };
            if entries.is_empty() {
                continue; // the empty-column rule's business
            }
            let (lo_j, hi_j) = (w.col_lower[j], w.col_upper[j]);
            if lo_j == f64::NEG_INFINITY && hi_j == f64::INFINITY {
                continue; // nothing finite to fix at
            }
            let cost = obj_sign * w.col_obj[j];
            // `d_j` over the box: the smallest value needs the largest `Σ a·y`, the largest the
            // smallest. An infinite term ends that side.
            let (mut sum_max, mut sum_min) = (0.0f64, 0.0f64);
            let (mut inf_max, mut inf_min) = (false, false);
            for &(i, a) in entries {
                if !w.row_alive[i] || a == 0.0 {
                    continue;
                }
                let y_lo = if s.wit_lo[i] == j {
                    s.y_lo[i]
                } else {
                    s.impl_lo[i].max(s.y_lo[i])
                };
                let y_hi = if s.wit_hi[i] == j {
                    s.y_hi[i]
                } else {
                    s.impl_hi[i].min(s.y_hi[i])
                };
                let (t_min, t_max) = if a > 0.0 {
                    (a * y_lo, a * y_hi)
                } else {
                    (a * y_hi, a * y_lo)
                };
                if t_max.is_finite() {
                    sum_max += t_max;
                } else {
                    inf_max = true;
                }
                if t_min.is_finite() {
                    sum_min += t_min;
                } else {
                    inf_min = true;
                }
                if inf_max && inf_min {
                    break;
                }
            }
            // The cost's own error bound narrows the test: only a reduced cost whose sign holds
            // across that bound decides the column.
            let e_cost = ERR_ZERO_FACTOR * w.obj_err[j];
            #[cfg(feature = "presolve-profile")]
            if (!inf_max
                && lo_j.is_finite()
                && cost - sum_max >= -DUAL_FEAS_TOL
                && cost - e_cost - sum_max < -DUAL_FEAS_TOL)
                || (!inf_min
                    && hi_j.is_finite()
                    && cost - sum_min <= DUAL_FEAS_TOL
                    && cost + e_cost - sum_min > DUAL_FEAS_TOL)
            {
                pprof::counts(|c| c.err_cost_holds += 1);
            }
            if !inf_max && lo_j.is_finite() && cost - e_cost - sum_max >= -DUAL_FEAS_TOL {
                Some(lo_j)
            } else if !inf_min && hi_j.is_finite() && cost + e_cost - sum_min <= DUAL_FEAS_TOL {
                Some(hi_j)
            } else {
                None
            }
        };
        let Some(value) = decision else {
            continue;
        };
        // The bounds this column witnessed stop being consequences of the model that remains.
        if let Some(entries) = w.cols[j].as_ref() {
            for &(i, _) in entries {
                if s.wit_lo[i] == j {
                    s.impl_lo[i] = f64::NEG_INFINITY;
                    s.wit_lo[i] = usize::MAX;
                }
                if s.wit_hi[i] == j {
                    s.impl_hi[i] = f64::INFINITY;
                    s.wit_hi[i] = usize::MAX;
                }
            }
        }
        w.obj_offset += w.col_obj[j] * value;
        remove_fixed_column(w, j, value);
        steps.push(Reduction::Fixed { orig_col: j, value });
        fixed += 1;
    }
    fixed
}

/// Drop rows whose activity `[act_min, act_max]` (from current column bounds)
/// lies inside `[row_lo, row_hi]`. Returns `true` if any rows were dropped.
fn drop_dominated_constraints<const LAYER: bool>(
    w: &mut Working,
    entries_scratch: &mut Vec<(usize, f64)>,
) -> bool {
    let m = w.row_lower.len();
    let mut any = false;

    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] == 0 {
            continue;
        }
        entries_scratch.clear();
        entries_scratch.extend(
            w.row_entries[i]
                .iter()
                .filter(|&&(j, _)| w.cols[j].is_some())
                .copied(),
        );
        let entries: &[(usize, f64)] = entries_scratch;
        if entries.is_empty() {
            continue;
        }

        // reason on the EFFECTIVE box so the rule keeps the carry's reach, then seat
        // whatever it leaned on (below) — the layer only shields bounds nothing consumed.
        // Compensated sums: the same activity primitive as propagation and the dominated drop.
        let act = RowActivity::of::<LAYER>(w, entries);
        let (act_min, act_max) = (act.fin_min.value(), act.fin_max.value());
        let (min_bounded, max_bounded) = (act.inf_min == 0, act.inf_max == 0);

        // Lower bound dominated: act_min >= row_lo (or row_lo is -inf).
        let lo_ok =
            !w.row_lower[i].is_finite() || (min_bounded && act_min >= w.row_lower[i] - FIX_TOL);
        // Upper bound dominated: act_max <= row_hi (or row_hi is +inf).
        let hi_ok =
            !w.row_upper[i].is_finite() || (max_bounded && act_max <= w.row_upper[i] + FIX_TOL);

        if lo_ok && hi_ok {
            // Seat the sides the redundancy argument used: `act_min` reads the lower bound of a
            // positive coefficient (upper of a negative), `act_max` the other side. Dropping the
            // row without seating them would leave the emitted model unable to reproduce the
            // argument that justified the drop.
            let need_min = w.row_lower[i].is_finite();
            let need_max = w.row_upper[i].is_finite();
            if LAYER && (need_min || need_max) {
                for &(j, a) in entries {
                    let (lower, upper) = if a > 0.0 {
                        (need_min, need_max)
                    } else {
                        (need_max, need_min)
                    };
                    seat_implied::<LAYER>(w, j, lower, upper);
                }
            }
            drop_row(w, i);
            any = true;
        }
    }
    any
}

/// **Non-zero cancellation, the containment case** (Achterberg, Bixby, Gu, Rothberg & Weninger
/// 2020, §5.3; Chang & McCormick). Take an equation `q: Σ_{j∈Q} a_j·x_j = b` and another row `r`
/// whose support contains `Q`, with `r`'s coefficients on `Q` equal to `s·a_j` for one scalar `s`.
/// Replacing `r` by `r − s·q` gives an equivalent model in which `r` has lost every entry of `Q`
/// and moved its sides by `s·b`; the feasible set, and so every solution, is unchanged, and no
/// postsolve step is needed. On two set-partitioning rows `Σ_A x = 1` and `Σ_B x = 1` with
/// `A ⊂ B`, the rewritten row is `Σ_{B∖A} x = 0`, which propagation then fixes at zero.
///
/// A row with the same support as `q` is the parallel-row rule's and is left alone. Candidates for
/// `r` are the rows holding `q`'s column with the fewest live rows, and an entry cancels when its
/// remainder is within the error bound of the folded coefficient, as in every fold. The pass
/// stops once it has scanned [`CANCEL_SCAN_PER_NNZ`] entries per live nonzero, so a dense model
/// cannot make it quadratic. Runs in the MIP mode only, so a pure LP's reductions are unchanged.
/// Returns how many rows it rewrote.
fn cancel_contained_equations(w: &mut Working) -> usize {
    let m = w.row_lower.len();
    let n = w.cols.len();
    let live_nnz: usize = (0..m)
        .filter(|&i| w.row_alive[i])
        .map(|i| w.row_nnz[i])
        .sum();
    let mut budget = CANCEL_SCAN_PER_NNZ.saturating_mul(live_nnz);
    // q's coefficients and their error bounds by column, and whether a column is in q.
    let mut coef_q = vec![0.0f64; n];
    let mut err_q = vec![0.0f64; n];
    let mut in_q = vec![false; n];
    let mut entries_q: Vec<(usize, f64, f64)> = Vec::new();
    let mut candidates: Vec<usize> = Vec::new();
    let mut rewritten = 0usize;
    for q in 0..m {
        if !w.row_alive[q] || w.row_nnz[q] < 2 {
            continue;
        }
        let b = w.row_lower[q];
        if !b.is_finite() || (w.row_upper[q] - b).abs() > EQ_TOL {
            continue;
        }
        entries_q.clear();
        entries_q.extend(
            w.row_entries[q]
                .iter()
                .zip(&w.row_err[q])
                .filter(|&(&(j, _), _)| w.cols[j].is_some())
                .map(|(&(j, a), &e)| (j, a, e)),
        );
        if entries_q.len() < 2 {
            continue;
        }
        let live_rows = |j: usize| {
            w.cols[j]
                .as_ref()
                .map_or(0, |c| c.iter().filter(|&&(r, _)| w.row_alive[r]).count())
        };
        let &(pivot, a_pivot, e_pivot) = entries_q
            .iter()
            .min_by_key(|&&(j, _, _)| live_rows(j))
            .expect("q has entries");
        candidates.clear();
        candidates.extend(
            w.cols[pivot]
                .as_ref()
                .expect("a live column")
                .iter()
                .filter(|&&(r, _)| r != q && w.row_alive[r])
                .map(|&(r, _)| r),
        );
        for &(j, a, e) in &entries_q {
            coef_q[j] = a;
            err_q[j] = e;
            in_q[j] = true;
        }
        for &r in &candidates {
            if budget == 0 {
                break;
            }
            budget = budget.saturating_sub(w.row_entries[r].len());
            if w.row_nnz[r] <= entries_q.len() {
                continue; // no strict containment
            }
            // r's coefficient on the pivot fixes the scalar; every other entry of q must match it.
            let Some((a_r_pivot, e_r_pivot)) = w.row_entries[r]
                .iter()
                .zip(&w.row_err[r])
                .find(|&(&(j, _), _)| j == pivot)
                .map(|(&(_, a), &e)| (a, e))
            else {
                continue;
            };
            let scale = a_r_pivot / a_pivot;
            // The quotient's error bound: the numerator's, plus the divisor's scaled by it.
            let e_scale = (e_r_pivot + scale.abs() * e_pivot) / a_pivot.abs();
            let mut matched = 0usize;
            let mut cancels = true;
            for (&(j, a_r), &e_r) in w.row_entries[r].iter().zip(&w.row_err[r]) {
                if w.cols[j].is_none() || !in_q[j] {
                    continue;
                }
                let rest = a_r - scale * coef_q[j];
                let e_rest = e_r
                    + scale.abs() * err_q[j]
                    + e_scale * coef_q[j].abs()
                    + UNIT_ROUNDOFF * (a_r.abs() + rest.abs());
                if rest.abs() >= FILL_TOL && rest.abs() > ERR_ZERO_FACTOR * e_rest {
                    cancels = false;
                    break;
                }
                matched += 1;
            }
            if !cancels || matched != entries_q.len() {
                continue;
            }
            for &(j, a, e) in &entries_q {
                let delta = -scale * a;
                let e_delta = scale.abs() * e + e_scale * a.abs() + UNIT_ROUNDOFF * delta.abs();
                fold_dep_into_row(w, r, j, delta, e_delta);
            }
            let shift = scale * b;
            let side = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
            if w.row_lower[r].is_finite() {
                w.row_lower[r] -= shift;
            }
            if w.row_upper[r].is_finite() {
                w.row_upper[r] -= shift;
            }
            w.rhs_err[r] += scale.abs() * w.rhs_err[q]
                + e_scale * b.abs()
                + UNIT_ROUNDOFF * (shift.abs() + side(w.row_lower[r]).max(side(w.row_upper[r])));
            w.dirty_row(r);
            w.bump_row_type_gen();
            rewritten += 1;
        }
        for &(j, _, _) in &entries_q {
            coef_q[j] = 0.0;
            err_q[j] = 0.0;
            in_q[j] = false;
        }
        if budget == 0 {
            break;
        }
    }
    if rewritten > 0 {
        w.refresh_singletons();
    }
    rewritten
}

/// **Row dominance, the packing case** — a `≤` row that another row implies is dropped. Take
/// `q: Σ_{j∈Q} a_j·x_j ≤ b_q`, with no lower side and every member at a lower bound of at least 0,
/// and a row `r: Σ_{j∈R} c_j·x_j ≤ b_r` whose support contains `Q`. When `0 ≤ a_j ≤ c_j` on `Q`,
/// `c_j ≥ 0` on `R ∖ Q` with those members' lower bounds at least 0 too, and `b_r ≤ b_q`, every
/// point `r` admits has `Σ_Q a_j·x_j ≤ Σ_Q c_j·x_j ≤ Σ_R c_j·x_j ≤ b_r ≤ b_q`, so `q` is redundant
/// and is dropped with no postsolve step. Two set-packing rows `Σ_A x ≤ 1` and `Σ_B x ≤ 1` with
/// `A ⊆ B` are the common case: dropping `A`'s row lets columns that differed only in it become
/// identical, for the dominated-twin rule.
///
/// Every comparison is exact in floating point, so round-off never makes a row look implied.
/// Candidates for `r` are the rows holding `q`'s column with the fewest live rows, under the same
/// scan budget as [`cancel_contained_equations`]. Runs in the MIP mode only, so a pure LP's
/// reductions are unchanged. Returns how many rows it dropped.
fn drop_implied_rows(w: &mut Working) -> usize {
    let m = w.row_lower.len();
    let n = w.cols.len();
    let live_nnz: usize = (0..m)
        .filter(|&i| w.row_alive[i])
        .map(|i| w.row_nnz[i])
        .sum();
    let mut budget = CANCEL_SCAN_PER_NNZ.saturating_mul(live_nnz);
    let mut coef_q = vec![0.0f64; n];
    let mut in_q = vec![false; n];
    let mut entries_q: Vec<(usize, f64)> = Vec::new();
    let mut candidates: Vec<usize> = Vec::new();
    let mut dropped = 0usize;
    for q in 0..m {
        if budget == 0 {
            break;
        }
        if !w.row_alive[q] || w.row_nnz[q] == 0 {
            continue;
        }
        let b_q = w.row_upper[q];
        if !b_q.is_finite() || w.row_lower[q] != f64::NEG_INFINITY {
            continue;
        }
        entries_q.clear();
        entries_q.extend(
            w.row_entries[q]
                .iter()
                .filter(|&&(j, _)| w.cols[j].is_some())
                .copied(),
        );
        if entries_q.is_empty()
            || entries_q
                .iter()
                .any(|&(j, a)| a <= 0.0 || w.col_lower[j] < 0.0)
        {
            continue;
        }
        let live_rows = |j: usize| {
            w.cols[j]
                .as_ref()
                .map_or(0, |c| c.iter().filter(|&&(r, _)| w.row_alive[r]).count())
        };
        let &(pivot, _) = entries_q
            .iter()
            .min_by_key(|&&(j, _)| live_rows(j))
            .expect("q has entries");
        candidates.clear();
        candidates.extend(
            w.cols[pivot]
                .as_ref()
                .expect("a live column")
                .iter()
                .filter(|&&(r, _)| r != q && w.row_alive[r])
                .map(|&(r, _)| r),
        );
        for &(j, a) in &entries_q {
            coef_q[j] = a;
            in_q[j] = true;
        }
        let mut implied = false;
        for &r in &candidates {
            if budget == 0 {
                break;
            }
            budget = budget.saturating_sub(w.row_entries[r].len());
            if w.row_upper[r] > b_q || w.row_nnz[r] < entries_q.len() {
                continue; // an infinite or larger upper side implies nothing about q
            }
            let mut matched = 0usize;
            let mut dominates = true;
            for &(j, c) in &w.row_entries[r] {
                if w.cols[j].is_none() {
                    continue;
                }
                if in_q[j] {
                    if coef_q[j] > c {
                        dominates = false;
                        break;
                    }
                    matched += 1;
                } else if c < 0.0 || w.col_lower[j] < 0.0 {
                    dominates = false;
                    break;
                }
            }
            if dominates && matched == entries_q.len() {
                implied = true;
                break;
            }
        }
        for &(j, _) in &entries_q {
            coef_q[j] = 0.0;
            in_q[j] = false;
        }
        if implied {
            // q leaves every column it held.
            for &(j, _) in &entries_q {
                if let Some(ce) = w.cols[j].as_mut() {
                    ce.retain(|&(r, _)| r != q);
                }
            }
            drop_row(w, q);
            dropped += 1;
        }
    }
    if dropped > 0 {
        w.refresh_singletons();
    }
    dropped
}

/// How many row entries [`cancel_contained_equations`] may scan per live nonzero in one pass: a
/// safety bound against a dense model making the pairwise search quadratic, set well above what
/// a sparse model's search needs, so it binds only where the search would otherwise blow up.
const CANCEL_SCAN_PER_NNZ: usize = 16;

/// Tolerance for dependent-equation comparisons — coefficient proportionality and
/// RHS consistency. Slightly looser than `FIX_TOL` to tolerate minor round-off in
/// the original data.
const DEP_TOL: f64 = 1e-8;

/// Duplicate-column merge size floor (input-model rows). Below it the rule's candidate scan costs
/// more than its merges save; above it, it pays. The m-gate pattern: a compiled constant, sweepable
/// via DefaultPresolve::dup_cols_min_rows.
// Duplicate-column merge size floor (input-model rows). Below it three 20-cycle ABBAs measured
// the rule zero-to-negative (node cells: the O(nnz) scan for zero merges; 25fv47/sctap2:
// path-change losses); above it sit every measured winner. The m-gate pattern: a compiled
// constant, sweepable via DefaultPresolve::dup_cols_min_rows.
const DUP_COLS_MIN_ROWS: usize = 1200;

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
/// **parallel-row merge** — the generalization of [`remove_dependent_equations`] to ALL
/// row types (runs INSTEAD of it under [`DefaultPresolve::parallel_rows`]). Two live rows with
/// identical column support and proportional coefficients (`a_i = λ·a_j`, `|λ| > DEP_TOL`)
/// constrain the same linear form `y = a_j·x`: row `i` contributes `y ∈ [lo_i, hi_i]/λ` (sides
/// swapped for `λ < 0`), so it folds into row `j` by bound **intersection** and drops. An empty
/// intersection (beyond `DEP_TOL`, relative) is infeasibility. The equality–equality case is
/// the point-intersection special case of this rule (same verdicts as the equality-only pass).
/// Dropping a row needs no reduction-log step — postsolve reconstructs primal `x` from column
/// reductions only, and a merged row constrains the surviving twin identically.
fn merge_parallel_rows(w: &mut Working) -> Result<bool, ()> {
    let m = w.row_lower.len();
    // Collect live rows with their sorted entry snapshots (any row type, not just equalities).
    let mut rows: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
    for i in 0..m {
        if !w.row_alive[i] {
            continue;
        }
        let mut ents: Vec<(usize, f64)> = w.row_entries[i]
            .iter()
            .filter(|&&(j, _)| w.cols[j].is_some())
            .copied()
            .collect();
        if ents.is_empty() {
            continue; // empty rows handled by the empty-row pass
        }
        ents.sort_unstable_by_key(|&(j, _)| j);
        rows.push((i, ents));
    }

    // Group by a deterministic hash of the column support (no per-row key allocation; a hash
    // collision only creates a mixed group whose pairs then FAIL the `ci == cj` proportional
    // check below — correctness never rests on the hash). Only same-support pairs can be
    // proportional, and a row's aliveness is only mutated from within its group.
    let support_hash = |ents: &[(usize, f64)]| -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (ents.len() as u64);
        for &(j, _) in ents {
            h ^= j as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    let mut group_of: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (k, (_, ents)) in rows.iter().enumerate() {
        let g = *group_of.entry(support_hash(ents)).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(k);
    }

    let mut changed = false;
    for group in &groups {
        for (a, &ki) in group.iter().enumerate() {
            for &kj in &group[a + 1..] {
                let (ri, ref ents_i) = rows[ki];
                let (rj, ref ents_j) = rows[kj];
                if !w.row_alive[ri] || !w.row_alive[rj] {
                    continue; // one was already merged away in this scan
                }
                // Proportionality scalar from the first entry pair; a near-zero λ would blow
                // the folded bounds up to ±huge for nothing — skip like a zero pivot.
                let lambda = match (ents_i.first(), ents_j.first()) {
                    (Some(&(_, ai0)), Some(&(_, aj0))) if aj0.abs() > DEP_TOL => ai0 / aj0,
                    _ => continue,
                };
                if !(lambda.is_finite() && lambda.abs() > DEP_TOL) {
                    continue;
                }
                let proportional = ents_i.len() == ents_j.len()
                    && ents_i
                        .iter()
                        .zip(ents_j.iter())
                        .all(|(&(ci, ai), &(cj, aj))| {
                            ci == cj && (ai - lambda * aj).abs() <= DEP_TOL * (1.0 + ai.abs())
                        });
                if !proportional {
                    continue;
                }
                // Row i in y = a_j·x units: divide its bounds by λ, swapping sides for λ < 0.
                let (yi_lo, yi_hi) = if lambda > 0.0 {
                    (w.row_lower[ri] / lambda, w.row_upper[ri] / lambda)
                } else {
                    (w.row_upper[ri] / lambda, w.row_lower[ri] / lambda)
                };
                let new_lo = w.row_lower[rj].max(yi_lo);
                let new_hi = w.row_upper[rj].min(yi_hi);
                if new_lo > new_hi + DEP_TOL * (1.0 + new_hi.abs()) {
                    return Err(()); // disjoint twin constraints — infeasible
                }
                if new_lo > w.row_lower[rj] {
                    w.row_lower[rj] = new_lo;
                }
                if new_hi < w.row_upper[rj] {
                    w.row_upper[rj] = new_hi;
                }
                drop_row(w, ri);
                changed = true;
            }
        }
    }
    Ok(changed)
}

/// Whether the duplicate-column rule may merge twin `k` into kept `j` (`a_k = λ·a_j`, so the pair
/// constrains the model only through `z = x_j + λ·x_k`) without losing an integral point, and how:
/// `Some((swap, λ))` merges with the roles swapped when `swap` (the twin kept, the kept removed,
/// `λ` then the inverse ratio), `None` refuses. Every value of `z` must split back into a point
/// with each integer member integral (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §6.3):
///
/// * two continuous columns always merge;
/// * an integer and a continuous column merge into a continuous `z` when the continuous term's
///   range covers the integer term's gaps: `|λ|·(u_k − ℓ_k) ≥ 1` for a continuous twin, and
///   `u_j − ℓ_j ≥ |λ|` for a continuous kept column;
/// * two integer columns merge into an integer `z` when `λ` is an integer and the image
///   `{x_j + λ·x_k}` has no holes, which holds when `u_j − ℓ_j ≥ |λ| − 1` (always at `|λ| = 1`).
///   A pair whose inverse ratio is the integer merges with its roles swapped, and `λ` is rounded
///   so that `z` and its split are exact.
///
/// Outside the MIP mode every column is continuous and every pair merges as it stands.
fn twin_merge(w: &Working, j: usize, k: usize, lambda: f64) -> Option<(bool, f64)> {
    let range = |c: usize| w.col_upper[c] - w.col_lower[c];
    match (w.is_int(j), w.is_int(k)) {
        (false, false) => Some((false, lambda)),
        (true, false) => (lambda.abs() * range(k) >= 1.0).then_some((false, lambda)),
        (false, true) => (range(j) >= lambda.abs()).then_some((false, lambda)),
        (true, true) => {
            let (swap, ratio, kept) = if lambda.abs() >= 1.0 {
                (false, lambda, j)
            } else {
                (true, 1.0 / lambda, k)
            };
            let ratio_int = ratio.round();
            // The ratio of two coefficients, each carrying its conversion error.
            let ratio_err = 2.0 * UNIT_ROUNDOFF * ratio.abs();
            (is_integral(ratio, ratio_err) && range(kept) >= ratio_int.abs() - 1.0)
                .then_some((swap, ratio_int))
        }
    }
}

/// The integer closest to zero in `[lo, hi]`, for splitting a merged column's value into integral
/// parts. The interval comes from a solved value and holds an integer up to that value's error, so
/// its ends are relaxed by [`MERGE_SPLIT_INT_TOL`]; an interval holding none (round-off beyond
/// that) yields its rounded midpoint.
fn integral_point(lo: f64, hi: f64) -> f64 {
    let (a, b) = (
        (lo - MERGE_SPLIT_INT_TOL).ceil(),
        (hi + MERGE_SPLIT_INT_TOL).floor(),
    );
    if a <= b {
        0.0_f64.max(a).min(b)
    } else {
        (0.5 * (lo + hi)).round()
    }
}

/// How far past an integer the ends of a merged column's split interval may sit from round-off in
/// the solved value: the default integrality tolerance.
const MERGE_SPLIT_INT_TOL: f64 = 1e-6;

/// **Dominated integer twins** — the MIP mode's exact-duplicate case of dominated columns
/// (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §6.4). Two integer columns `j` and `k` with
/// the same coefficient in every row, where `j` costs no more (in minimization form): moving one
/// unit from `k` to `j` leaves every row unchanged and does not raise the cost, so repeating the
/// move from an optimal point reaches an optimal point with `x_k = ℓ_k` or `x_j = u_j`. The column
/// `k` is fixed at `ℓ_k` when that disjunction forces it:
///
/// * `u_j` is infinite, so `x_j = u_j` cannot hold; or
/// * some row makes `x_j = u_j` and `x_k ≥ ℓ_k + 1` incompatible: with coefficient `a > 0` and a
///   finite upper side `r`, the rest of the row's minimum activity plus `a·u_j + a·(ℓ_k + 1)`
///   exceeds `r` by more than [`TWIN_CONFLICT_TOL`]` · max(1, |r|)` and the sums' error bound
///   (the side's running bound, the coefficients' over their boxes, the summation's rounding);
///   with `a < 0` and a finite lower side, the mirror. A set-partitioning row holding both
///   binaries is the common case: `x_j = 1` forces `x_k = 0` there.
///
/// In each group of identical columns, `j` is the cheapest member (the first among equal costs),
/// and every other member is compared with `j` alone. Moving units from each of them onto `j` in
/// turn keeps the disjunction for all of them at once, and it stops two members of equal cost
/// from each fixing the other.
///
/// Integer bounds are integral here (the MIP mode rounds them), so the fixed value is integral and
/// the one-unit move is a move between integer points. Only identical columns are compared, found
/// by an exact hash of their live rows and coefficients. Runs in the MIP mode only. Returns how
/// many columns it fixed.
fn fix_dominated_twins(w: &mut Working, obj_sign: f64, steps: &mut Vec<Reduction>) -> usize {
    use std::collections::HashMap;
    let n = w.cols.len();
    // Group the live integer columns by their exact live support and coefficients.
    let mut groups: HashMap<Vec<(usize, u64)>, Vec<usize>> = HashMap::new();
    for j in 0..n {
        if !w.is_int(j) {
            continue;
        }
        let Some(entries) = w.cols[j].as_ref() else {
            continue;
        };
        let mut key: Vec<(usize, u64)> = entries
            .iter()
            .filter(|&&(r, a)| w.row_alive[r] && a != 0.0)
            .map(|&(r, a)| (r, a.to_bits()))
            .collect();
        if key.is_empty() {
            continue; // empty columns are the empty-column rule's business
        }
        key.sort_unstable();
        groups.entry(key).or_default().push(j);
    }
    // A conflict must clear the sums' error bound, so round-off never reads as one.
    let mut sums = RowSums::of(w);
    let mut fixed = 0usize;
    for (key, members) in groups {
        if members.len() < 2 {
            continue;
        }
        // The cheapest member in minimization form, the first among equal costs.
        let cost = |c: usize| obj_sign * w.col_obj[c];
        let j = *members
            .iter()
            .min_by(|&&x, &&y| cost(x).total_cmp(&cost(y)))
            .expect("a group has members");
        for &k in &members {
            if k == j {
                continue;
            }
            let (u_j, l_k) = (w.col_upper[j], w.col_lower[k]);
            if !l_k.is_finite() {
                continue;
            }
            let forced = !u_j.is_finite()
                || key.iter().any(|&(r, bits)| {
                    let a = f64::from_bits(bits);
                    // The rest of the row, without j and k, at its least (a > 0 against the upper
                    // side) or greatest (a < 0 against the lower side) activity.
                    let tol = |side: f64| TWIN_CONFLICT_TOL * side.abs().max(1.0) + sums.err[r];
                    let push = a * u_j + a * (l_k + 1.0);
                    if a > 0.0 && w.row_upper[r].is_finite() {
                        sums.rest(w, r, &[(j, a), (k, a)], true)
                            .is_some_and(|min| min + push > w.row_upper[r] + tol(w.row_upper[r]))
                    } else if a < 0.0 && w.row_lower[r].is_finite() {
                        sums.rest(w, r, &[(j, a), (k, a)], false)
                            .is_some_and(|max| max + push < w.row_lower[r] - tol(w.row_lower[r]))
                    } else {
                        false
                    }
                });
            if !forced {
                continue;
            }
            sums.remove_col(w, k);
            w.obj_offset += w.col_obj[k] * l_k;
            remove_fixed_column(w, k, l_k);
            steps.push(Reduction::Fixed {
                orig_col: k,
                value: l_k,
            });
            fixed += 1;
        }
    }
    fixed
}

/// Each live row's activity range over the current column bounds: the finite parts of its least
/// and greatest activity, the count of infinite terms in each, and an error bound on the sums (the
/// side's running bound, each coefficient's over its box, and the summation's rounding).
struct RowSums {
    lo: Vec<f64>,
    hi: Vec<f64>,
    lo_inf: Vec<u32>,
    hi_inf: Vec<u32>,
    err: Vec<f64>,
}

impl RowSums {
    fn of(w: &Working) -> Self {
        let m = w.row_lower.len();
        let mut s = Self {
            lo: vec![0.0; m],
            hi: vec![0.0; m],
            lo_inf: vec![0; m],
            hi_inf: vec![0; m],
            err: vec![0.0; m],
        };
        for r in 0..m {
            if !w.row_alive[r] {
                continue;
            }
            let (mut mag, mut terms) = (0.0f64, 0usize);
            for (&(j, a), &e) in w.row_entries[r].iter().zip(&w.row_err[r]) {
                if w.cols[j].is_none() || a == 0.0 {
                    continue;
                }
                let (lo, hi) = (w.col_lower[j], w.col_upper[j]);
                let (t_lo, t_hi) = term_range(a, lo, hi);
                if t_lo.is_finite() {
                    s.lo[r] += t_lo;
                } else {
                    s.lo_inf[r] += 1;
                }
                if t_hi.is_finite() {
                    s.hi[r] += t_hi;
                } else {
                    s.hi_inf[r] += 1;
                }
                let finite = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
                mag += finite(t_lo).max(finite(t_hi));
                s.err[r] += e * finite(lo).max(finite(hi));
                terms += 1;
            }
            s.err[r] += w.rhs_err[r] + (terms as f64) * UNIT_ROUNDOFF * mag;
        }
        s
    }

    /// Row `r`'s activity without the listed `(column, coefficient)` terms, at its least
    /// (`least`) or greatest; `None` while another infinite term remains.
    fn rest(&self, w: &Working, r: usize, skip: &[(usize, f64)], least: bool) -> Option<f64> {
        let (sum, inf) = if least {
            (self.lo[r], self.lo_inf[r])
        } else {
            (self.hi[r], self.hi_inf[r])
        };
        let (mut own, mut own_inf) = (0.0f64, 0u32);
        for &(c, a) in skip {
            let (t_lo, t_hi) = term_range(a, w.col_lower[c], w.col_upper[c]);
            let t = if least { t_lo } else { t_hi };
            if t.is_finite() {
                own += t;
            } else {
                own_inf += 1;
            }
        }
        (inf == own_inf).then_some(sum - own)
    }

    /// Take column `k`'s terms out of the sums, over its current bounds. Called before `k` is
    /// fixed: its rows' sides then shift by `a·value`, so the sums must describe the rows without it.
    fn remove_col(&mut self, w: &Working, k: usize) {
        for &(r, a) in w.cols[k].as_ref().expect("a live column") {
            if !w.row_alive[r] || a == 0.0 {
                continue;
            }
            let (t_lo, t_hi) = term_range(a, w.col_lower[k], w.col_upper[k]);
            if t_lo.is_finite() {
                self.lo[r] -= t_lo;
            } else {
                self.lo_inf[r] -= 1;
            }
            if t_hi.is_finite() {
                self.hi[r] -= t_hi;
            } else {
                self.hi_inf[r] -= 1;
            }
        }
    }
}

/// **Dominated columns**, the pairwise form (Gamrath, Koch, Martin, Miltenberger & Weninger 2015;
/// Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §6.4). Write each column with a sign, `s·x`,
/// and compare two columns in minimization form. Column `j` (sign `s`) **dominates** column `k`
/// (sign `t`) when `s·c_j ≤ t·c_k` and, in every row, `s·a_j` helps the row at least as much as
/// `t·a_k`: no larger in a `≤` row, no smaller in a `≥` row, equal in an equation or a ranged row.
/// Moving `δ ≥ 0` from `t·x_k` onto `s·x_j` then keeps every row satisfied and does not raise the
/// cost, and it keeps every bound unless it pushes `s·x_j` past its own bound in that direction.
///
/// That bound is what the rule tests. It is either infinite, or **implied by a row**: the row and
/// the other members' bounds force it, so the moved point, which satisfies the row, keeps it too.
/// Then any optimum can be moved to one with `t·x_k` at its least, so `x_k` is fixed at `ℓ_k`
/// (sign `+`) or `u_k` (sign `−`). An integer `j` needs an integer `k`, so the move is integral;
/// a continuous `j` may take an integer `k`'s units.
///
/// Every comparison is exact on the stored values. What a coefficient's running error bound can
/// still hide moves a row by that bound times the move, so the two columns' bounds over the move's
/// reach, `u_k − ℓ_k`, must fit each row's feasibility allowance, `feas_tol · max(1, |side|)`; a
/// `k` with an infinite range is refused. The implication is allowed the same allowance, and is
/// refused when the activity sums' error bound exceeds it.
///
/// **Candidates.** Every `k` that `j` dominates holds an entry in each row where `j` uses the row's
/// finite side (or in any equation `j` is in), so the candidates are the members of the shortest
/// such row. A `j` with no such row is skipped. The walk is bounded by the non-zero cancellation's
/// scan budget. Fixings apply one at a time and each is checked on the model as it then stands, so
/// two columns that dominate each other fix one of them, not both. Runs in the MIP mode only.
/// Returns how many columns it fixed.
fn fix_dominated_pairs(w: &mut Working, obj_sign: f64, steps: &mut Vec<Reduction>) -> usize {
    let (m, n) = (w.row_lower.len(), w.cols.len());
    // A column-major copy of the live entries with their error bounds, sorted by row.
    let mut start = vec![0usize; n + 1];
    for r in 0..m {
        if !w.row_alive[r] {
            continue;
        }
        for &(j, a) in &w.row_entries[r] {
            if w.cols[j].is_some() && a != 0.0 {
                start[j + 1] += 1;
            }
        }
    }
    for j in 0..n {
        start[j + 1] += start[j];
    }
    let live_nnz = start[n];
    let mut fill = start.clone();
    let mut entries = vec![(0usize, 0.0f64, 0.0f64); live_nnz];
    for r in 0..m {
        if !w.row_alive[r] {
            continue;
        }
        for (&(j, a), &e) in w.row_entries[r].iter().zip(&w.row_err[r]) {
            if w.cols[j].is_some() && a != 0.0 {
                entries[fill[j]] = (r, a, e);
                fill[j] += 1;
            }
        }
    }
    drop(fill);
    // Each row's feasibility allowance, against its tighter finite side.
    let allow: Vec<f64> = (0..m)
        .map(|r| {
            let (lo, hi) = (w.row_lower[r], w.row_upper[r]);
            let side = match (lo.is_finite(), hi.is_finite()) {
                (true, true) => lo.abs().min(hi.abs()),
                (true, false) => lo.abs(),
                (false, true) => hi.abs(),
                (false, false) => f64::INFINITY,
            };
            w.int_feas_tol * side.max(1.0)
        })
        .collect();
    let mut sums = RowSums::of(w);
    let mut budget = CANCEL_SCAN_PER_NNZ.saturating_mul(live_nnz);
    // `j`'s signed coefficients and error bounds, stamped by row; `must` marks the rows every
    // dominated column has to hold.
    let mut stamp = vec![usize::MAX; m];
    let mut coef = vec![0.0f64; m];
    let mut cerr = vec![0.0f64; m];
    let mut must = vec![false; m];
    let mut cands: Vec<usize> = Vec::new();
    let mut fixed = 0usize;
    'cols: for j in 0..n {
        for s in [1.0f64, -1.0] {
            if w.cols[j].is_none() {
                continue 'cols;
            }
            let (col_j, bound_j) = (
                &entries[start[j]..start[j + 1]],
                if s > 0.0 {
                    w.col_upper[j]
                } else {
                    w.col_lower[j]
                },
            );
            if col_j.is_empty() {
                continue 'cols;
            }
            budget = budget.saturating_sub(col_j.len());
            if budget == 0 {
                break 'cols;
            }
            // Is s·x_j free to grow: an infinite bound, or one a row implies?
            let free = !bound_j.is_finite()
                || col_j.iter().any(|&(r, a, _)| {
                    let upper_side = s * a > 0.0;
                    let side = if upper_side {
                        w.row_upper[r]
                    } else {
                        w.row_lower[r]
                    };
                    if !side.is_finite() {
                        return false;
                    }
                    let allowance = w.int_feas_tol * side.abs().max(1.0) - sums.err[r];
                    if allowance < 0.0 {
                        return false;
                    }
                    // The row's slack beyond x_j at its bound, from the rest at its least
                    // (against the upper side) or greatest (against the lower side).
                    sums.rest(w, r, &[(j, a)], upper_side).is_some_and(|rest| {
                        let gap = if upper_side {
                            side - rest - a * bound_j
                        } else {
                            a * bound_j - side + rest
                        };
                        gap <= allowance
                    })
                });
            if !free {
                continue;
            }
            // Stamp j, mark the rows a dominated column must hold, and pick the shortest of them.
            // `reach_j` caps how far a move may go before j's own error bounds use up a row's
            // allowance.
            let (mut n_must, mut pick, mut reach_j) = (0usize, None::<usize>, f64::INFINITY);
            for &(r, a, e) in col_j {
                let sa = s * a;
                let (has_lo, has_hi) = (w.row_lower[r].is_finite(), w.row_upper[r].is_finite());
                stamp[r] = j;
                coef[r] = sa;
                cerr[r] = e;
                // Two-sided rows bind k's coefficient to j's; a one-sided row only where j uses it.
                must[r] = match (has_lo, has_hi) {
                    (true, true) => true,
                    (false, true) => sa > 0.0,
                    (true, false) => sa < 0.0,
                    (false, false) => false,
                };
                if e > 0.0 {
                    reach_j = reach_j.min(allow[r] / e);
                }
                if must[r] {
                    n_must += 1;
                    if pick.is_none_or(|p| w.row_nnz[r] < w.row_nnz[p]) {
                        pick = Some(r);
                    }
                }
            }
            let Some(pick) = pick else { continue };
            if w.row_nnz[pick] < 2 {
                continue;
            }
            let int_j = w.is_int(j);
            cands.clear();
            cands.extend(
                w.row_entries[pick]
                    .iter()
                    .filter(|&&(k, a)| k != j && a != 0.0 && w.cols[k].is_some())
                    .map(|&(k, _)| k),
            );
            for &k in &cands {
                if w.cols[k].is_none() || (int_j && !w.is_int(k)) {
                    continue;
                }
                // The move takes at most k's range from k to j.
                let reach = w.col_upper[k] - w.col_lower[k];
                if reach > reach_j {
                    continue;
                }
                let col_k = &entries[start[k]..start[k + 1]];
                for t in [1.0f64, -1.0] {
                    let value = if t > 0.0 {
                        w.col_lower[k]
                    } else {
                        w.col_upper[k]
                    };
                    if !value.is_finite()
                        || s * obj_sign * w.col_obj[j] > t * obj_sign * w.col_obj[k]
                    {
                        continue;
                    }
                    budget = budget.saturating_sub(col_k.len());
                    if budget == 0 {
                        break 'cols;
                    }
                    let mut hits = 0usize;
                    let dominates = col_k.iter().all(|&(r, a, e)| {
                        let ta = t * a;
                        let (has_lo, has_hi) =
                            (w.row_lower[r].is_finite(), w.row_upper[r].is_finite());
                        let (sa, ej) = if stamp[r] == j {
                            hits += usize::from(must[r]);
                            (coef[r], cerr[r])
                        } else {
                            (0.0, 0.0)
                        };
                        // Exact on the stored values; the two error bounds over the move's reach
                        // must fit the row's allowance.
                        let holds = if has_lo && has_hi {
                            sa == ta
                        } else if has_hi {
                            sa <= ta
                        } else if has_lo {
                            sa >= ta
                        } else {
                            true
                        };
                        holds && (ej + e) * reach <= allow[r]
                    });
                    if !dominates || hits != n_must {
                        continue;
                    }
                    sums.remove_col(w, k);
                    w.obj_offset += w.col_obj[k] * value;
                    remove_fixed_column(w, k, value);
                    steps.push(Reduction::Fixed { orig_col: k, value });
                    fixed += 1;
                    break;
                }
            }
        }
    }
    fixed
}

/// A term `a·x`'s least and greatest value over `x ∈ [lo, hi]`.
fn term_range(a: f64, lo: f64, hi: f64) -> (f64, f64) {
    if a > 0.0 {
        (a * lo, a * hi)
    } else {
        (a * hi, a * lo)
    }
}

/// How far past a row's side, relative to `max(1, |side|)`, the twin conflict test must reach
/// beyond the activity sums' own error bound: the feasibility tolerance's order, so a row that
/// `x_j = u_j`, `x_k = ℓ_k + 1` would violate only by round-off is not called a conflict.
const TWIN_CONFLICT_TOL: f64 = 1e-6;

/// **Duplicate-column merge** — the *column* half of duplicate elimination, as HiGHS does it (see
/// [`DefaultPresolve::dup_cols`]). Two live columns with identical live-row support, proportional
/// coefficients (`a_k = λ·a_j`) AND objective coefficients proportional by the same `λ` constrain
/// the model only through `z = x_j + λ·x_k`, so the twin `k` folds into the kept `j` by
/// Minkowski-summed bounds and is removed. The fold cannot create infeasibility (the sum of two
/// non-empty intervals is non-empty), so unlike the row merge this pass returns a plain `bool`.
/// Postsolve splits `z` back (see [`Reduction::Merged`]).
fn merge_duplicate_cols(w: &mut Working, steps: &mut Vec<Reduction>) -> bool {
    let n = w.cols.len();
    // Pass 1 — allocation-free candidate screen. A COMMUTATIVE support hash (wrapping sum of a
    // per-row-id mix, salted with the live length) is computed straight off the column store: no
    // snapshot, no sort, no per-column allocation. The first ABBA's node leg priced the
    // snapshot-per-column version at a measurable LOSS (1.4–4.3% of sub-10 ms node walls,
    // iteration-identical — pure scan mechanics); under this screen a no-pair model pays one
    // O(nnz) read pass and two flat vectors. Commutativity makes the sort unnecessary here; the
    // order-sensitive exact check still runs on sorted snapshots below, and a collision only
    // creates a mixed group whose pairs then fail it — correctness never rests on the hash.
    fn mix(r: u64) -> u64 {
        // splitmix64 finalizer, used as a per-element mix under wrapping add.
        let mut z = r.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    let mut bucket_count: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
    let mut col_hash: Vec<u64> = vec![0; n];
    let mut col_live: Vec<bool> = vec![false; n];
    for j in 0..n {
        let Some(ents_raw) = w.cols[j].as_ref() else {
            continue;
        };
        // Scale for value-shape hashing: the max-|v| live entry, ties broken by smallest row id
        // so a proportional pair picks the SAME anchor entry and lands in the same bucket with
        // the same sign convention (HiGHS's duplicate elimination uses the same tie rule for its
        // scales).
        let mut scale = 0.0f64;
        let mut scale_row = usize::MAX;
        let mut len: u64 = 0;
        for &(r, v) in ents_raw {
            if w.row_alive[r] {
                len += 1;
                if v.abs() > scale.abs() || (v.abs() == scale.abs() && r < scale_row) {
                    scale = v;
                    scale_row = r;
                }
            }
        }
        if len == 0 {
            continue; // empty columns are the empty-column rule's business
        }
        // Value-aware hash: quantize v/scale at 1e-9 (the DEP_TOL class) so proportional pairs
        // collide while same-SUPPORT-but-different-shape column families — endemic on B&B-node
        // models (bin-packing/scheduling patterns) — land in distinct buckets. Without the value
        // term those families all shared one bucket and the pairwise verify loop ran O(k²) per
        // family per pass: the whole node-leg tax the first two ABBAs measured (binkar10_1 paid
        // ~1.2% wall for ZERO merges). Quantization can split a borderline pair across a rounding
        // edge — a missed REDUCTION, never a wrong answer; the exact DEP_TOL check below stays
        // the sole admitter.
        let mut h: u64 = 0;
        for &(r, v) in ents_raw {
            if w.row_alive[r] {
                let q = (v / scale * 1e9).round() as i64 as u64;
                h = h.wrapping_add(mix((r as u64) ^ q.rotate_left(17)));
            }
        }
        col_hash[j] = h ^ len.rotate_left(32);
        col_live[j] = true;
        *bucket_count.entry(col_hash[j]).or_insert(0) += 1;
    }

    // Pass 2 — materialize sorted live-row snapshots ONLY for columns whose bucket has company,
    // and group by the same commutative hash.
    let mut cols: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
    let mut group_of: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for j in 0..n {
        if !col_live[j] || bucket_count[&col_hash[j]] < 2 {
            continue;
        }
        let ents_raw = w.cols[j].as_ref().expect("screened column is live");
        let mut ents: Vec<(usize, f64)> = ents_raw
            .iter()
            .filter(|&&(r, _)| w.row_alive[r])
            .copied()
            .collect();
        ents.sort_unstable_by_key(|&(r, _)| r);
        let k = cols.len();
        cols.push((j, ents));
        let g = *group_of.entry(col_hash[j]).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(k);
    }

    let mut changed = false;
    for group in &groups {
        for (a, &kj) in group.iter().enumerate() {
            for &kk in &group[a + 1..] {
                let (mut j, ref ents_j) = cols[kj];
                let (mut k, ref ents_k) = cols[kk];
                if w.cols[j].is_none() || w.cols[k].is_none() {
                    continue; // one was already merged away in this scan
                }
                // Proportionality scalar from the first entry pair: a_k = λ·a_j. A near-zero λ
                // would fold degenerate bounds for nothing — skip like a zero pivot.
                let mut lambda = match (ents_k.first(), ents_j.first()) {
                    (Some(&(_, ak0)), Some(&(_, aj0))) if aj0.abs() > DEP_TOL => ak0 / aj0,
                    _ => continue,
                };
                if !(lambda.is_finite() && lambda.abs() > DEP_TOL) {
                    continue;
                }
                let proportional = ents_j.len() == ents_k.len()
                    && ents_j
                        .iter()
                        .zip(ents_k.iter())
                        .all(|(&(rj, aj), &(rk, ak))| {
                            rj == rk && (ak - lambda * aj).abs() <= DEP_TOL * (1.0 + ak.abs())
                        });
                if !proportional {
                    continue;
                }
                // The objective must be proportional by the SAME λ — otherwise one direction is
                // strictly better and this is the dominated-column case, not a merge.
                if (w.col_obj[k] - lambda * w.col_obj[j]).abs()
                    > DEP_TOL * (1.0 + w.col_obj[k].abs())
                {
                    continue;
                }
                // The MIP mode: `z` must split back into an integral value for every integer
                // column of the pair (see `twin_merge`).
                let Some((swap, merge_lambda)) = twin_merge(w, j, k, lambda) else {
                    continue;
                };
                if swap {
                    std::mem::swap(&mut j, &mut k);
                }
                lambda = merge_lambda;
                let (kept_int, twin_int) = (w.is_int(j), w.is_int(k));
                // Record pre-merge bounds, then fold the twin into the kept column: the
                // Minkowski sum [lo_j, hi_j] + λ·[lo_k, hi_k], sides swapped for λ < 0. The
                // sign cases keep ±inf arithmetic same-signed, so no NaN can form.
                let (kept_lo, kept_hi) = (w.col_lower[j], w.col_upper[j]);
                let (twin_lo, twin_hi) = (w.col_lower[k], w.col_upper[k]);
                if lambda > 0.0 {
                    w.col_lower[j] = kept_lo + lambda * twin_lo;
                    w.col_upper[j] = kept_hi + lambda * twin_hi;
                    w.bump_act_gen();
                } else {
                    w.col_lower[j] = kept_lo + lambda * twin_hi;
                    w.col_upper[j] = kept_hi + lambda * twin_lo;
                    w.bump_act_gen();
                }
                // Remove the twin from every live row's CSR entry; its column store goes whole.
                let twin_rows: Vec<(usize, f64)> =
                    w.cols[k].as_ref().expect("twin is live").clone();
                for (r, _) in twin_rows {
                    if !w.row_alive[r] {
                        continue;
                    }
                    w.remove_row_col(r, k);
                    w.row_nnz[r] -= 1;
                    // The twin's death touches exactly the rows this loop walks.
                    w.dirty_row(r);
                }
                w.cols[k] = None;
                w.bump_row_type_gen();
                // `x_j` now stands for the combined direction `z = x_j + λ·x_k`, so every
                // implied bound recorded against the two old variables is about something that no
                // longer exists. Retire both; the next propagation pass re-derives against `z`.
                w.forget_implied_col(j);
                w.forget_implied_col(k);
                // An integer kept column that absorbs a continuous twin stands for a continuous `z`.
                if kept_int && !twin_int {
                    w.int_col[j] = false;
                }
                steps.push(Reduction::Merged {
                    orig_col: k,
                    kept_orig_col: j,
                    scale: lambda,
                    kept_lo,
                    kept_hi,
                    twin_lo,
                    twin_hi,
                    kept_int,
                    twin_int,
                });
                changed = true;
            }
        }
    }
    if changed {
        w.refresh_singletons();
    }
    changed
}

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

    // Group rows by their column support before the pairwise scan: proportionality requires the
    // *identical* sparsity pattern (`ci == cj` for every entry), so a cross-support pair can never
    // drop a row or prove infeasibility — the old all-pairs sweep paid O(E²) length checks per
    // pass (and the fixpoint runs ~100–200 passes; measured 56–84% of the whole presolve on
    // ganges/czprob/greenbea) only to fail them. A row's aliveness is only ever mutated from
    // within its own group, so visiting same-support pairs in the same relative order yields the
    // identical drop set and the identical infeasibility verdict. Groups are visited in
    // first-appearance order to keep the scan fully deterministic.
    let mut group_of: std::collections::HashMap<Vec<usize>, usize> =
        std::collections::HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (k, (_, ents)) in eq_rows.iter().enumerate() {
        let key: Vec<usize> = ents.iter().map(|&(j, _)| j).collect();
        let g = *group_of.entry(key).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(k);
    }

    let mut dropped = false;
    for group in &groups {
        for (a, &ki) in group.iter().enumerate() {
            for &kj in &group[a + 1..] {
                let (ri, ref ents_i) = eq_rows[ki];
                let (rj, ref ents_j) = eq_rows[kj];
                if !w.row_alive[ri] || !w.row_alive[rj] {
                    continue; // one was already dropped in this scan
                }
                // Derive proportionality scalar from the first entry pair.
                let lambda = match (ents_i.first(), ents_j.first()) {
                    (Some(&(_, ai0)), Some(&(_, aj0))) if aj0.abs() > DEP_TOL => ai0 / aj0,
                    _ => continue, // zero pivot — skip
                };
                // Check that every column index and coefficient satisfies the same ratio.
                let proportional =
                    ents_i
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
    }
    Ok(dropped)
}

/// **Implied-free column singleton in an inequality row** — Andersen & Andersen (1995)'s free
/// column singleton, on the field's reading of a row whose dual sign is implied. `x_j` appears in
/// one row `r` (`l ≤ a·x_j + Σ_k a_k x_k ≤ u`) with cost `c ≠ 0`, and its box is implied — each
/// finite side certified from `r` itself with the other members' model boxes, or (under the layer)
/// from its source row. A free column's dual constraint is an equation, `y_r = c / a`, so the
/// row's dual sign is known and complementary slackness binds the row at one side: `y_r > 0` at
/// `l`, `y_r < 0` at `u`. Equivalently, from any feasible point `x_j` alone (it is in no other
/// row) can be moved toward that side at a strictly improving cost until the row binds, staying
/// inside the box the row implies — so an optimal solution with the row tight exists, the row
/// becomes an equality there, and `x_j` is eliminated through it with no fill (nothing else
/// carries the column). The chosen side infinite means the objective is unbounded along `x_j`;
/// the rule leaves that to the solver. Zero cost is the slack absorption's case.
///
/// Objective: `obj_offset += c·side/a`, `col_obj[k] −= c·a_k/a`; postsolve rebuilds
/// `x_j = side/a − Σ_k (a_k/a)·x_k` from [`Reduction::Substituted`]. Returns how many columns
/// were substituted.
fn substitute_free_singletons<const LAYER: bool>(
    w: &mut Working,
    steps: &mut Vec<Reduction>,
) -> u32 {
    let n = w.cols.len();
    let mut count = 0u32;
    for j in 0..n {
        let (i, a) = {
            let Some(entries) = w.cols[j].as_ref() else {
                continue;
            };
            if entries.len() != 1 {
                continue;
            }
            entries[0]
        };
        // An integer column is never substituted out (the MIP mode; always false otherwise).
        if !w.row_alive[i] || a == 0.0 || w.is_int(j) {
            continue;
        }
        let (lo_r, hi_r) = (w.row_lower[i], w.row_upper[i]);
        if lo_r == hi_r {
            continue; // an equality row: the substitution scan's business
        }
        let c = w.col_obj[j];
        if c.abs() <= FIX_TOL {
            continue; // zero cost: the slack absorption's business
        }
        // The pivot must be a stable one against the row it is eliminated through.
        let max_abs = w.row_entries[i]
            .iter()
            .filter(|&&(k, _)| w.cols[k].is_some())
            .map(|&(_, v)| v.abs())
            .fold(0.0, f64::max);
        if a.abs() < (SUBST_PIVOT_STABILITY * max_abs).max(PIVOT_TOL) {
            continue;
        }
        let (lo_j, hi_j) = (w.col_lower[j], w.col_upper[j]);
        let lower_ok = lo_j == f64::NEG_INFINITY
            || layer_side_certified(w, j, i, lo_j, true)
            || (LAYER && side_redundant(w, j, true));
        if !lower_ok {
            continue;
        }
        let upper_ok = hi_j == f64::INFINITY
            || layer_side_certified(w, j, i, hi_j, false)
            || (LAYER && side_redundant(w, j, false));
        if !upper_ok {
            continue;
        }
        // `y_r = c / a`: positive binds the row at its lower side, negative at its upper.
        let side = if c / a > 0.0 { lo_r } else { hi_r };
        if !side.is_finite() {
            continue; // unbounded along x_j — the solver reports it
        }
        let intercept = side / a;
        let deps: Vec<(usize, f64)> = w.row_entries[i]
            .iter()
            .filter(|&&(k, _)| k != j && w.cols[k].is_some())
            .map(|&(k, b)| (k, b / a))
            .collect();
        w.obj_offset += c * intercept;
        for &(k, sub_coeff) in &deps {
            w.transfer_cost(k, j, sub_coeff, UNIT_ROUNDOFF * sub_coeff.abs());
        }
        for &(k, _) in &deps {
            if let Some(ce) = w.cols[k].as_mut() {
                ce.retain(|&(r, _)| r != i);
            }
        }
        drop_row(w, i);
        w.cols[j] = None;
        w.forget_implied_col(j);
        w.refresh_singletons();
        steps.push(Reduction::Substituted {
            orig_col: j,
            intercept,
            deps,
        });
        count += 1;
    }
    count
}

fn drop_row(w: &mut Working, i: usize) {
    w.row_alive[i] = false;
    w.row_nnz[i] = 0;
    w.row_singleton[i] = None;
    w.dirty_row(i);
    w.bump_row_type_gen();
    // an implied bound is a consequence of its source row; the row leaving the model
    // retires it. Every row removal in the fixpoint funnels through here, so this is the one
    // place the layer's live-source invariant needs to hold.
    w.forget_implied_from(i);
}

#[cfg(test)]
thread_local! {
    /// Remove a sweep's fixed columns column by column, as the reference the sweep must match.
    static COLUMN_BY_COLUMN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The columns one sweep of the fixed-column rule removes, taken out of their rows together at the
/// sweep's end. [`remove_fixed_column`] takes one column out of each of its rows at once, shifting
/// the row's later entries every time, which is quadratic in a dense row: a neighbourhood of a
/// 128,161-column model whose propagation fixed most of its columns spent 3.9 s in this sweep.
/// The result is the one [`remove_fixed_column`] gives column by column, bit for bit: the row
/// sides move in the same order, each row's error bound takes its terms in ascending column
/// order, and each row keeps its other entries in their order.
#[derive(Default)]
struct FixedSweep {
    /// Each removed entry of a live row: its row, its column, the column's coefficient and value.
    hits: Vec<(usize, usize, f64, f64)>,
}

impl FixedSweep {
    /// Fix column `j` at `value`: its value moves into the sides of its live rows now, and its
    /// entries leave those rows at [`FixedSweep::finish`].
    fn remove(&mut self, w: &mut Working, j: usize, value: f64) {
        #[cfg(test)]
        if COLUMN_BY_COLUMN.with(std::cell::Cell::get) {
            remove_fixed_column(w, j, value);
            return;
        }
        #[cfg(feature = "presolve-profile")]
        xstar_probe::check_fixed(j, value, "remove_fixed_column");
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
            self.hits.push((i, j, a, value));
            w.dirty_row(i);
        }
    }

    /// Take every removed column out of its rows, one pass over each row it touched, and add each
    /// removed entry's error to its row's bound, in ascending column order as the column-by-column
    /// removal does.
    fn finish(mut self, w: &mut Working) {
        if self.hits.is_empty() {
            return;
        }
        // Stable: within a row the hits stay in the order the sweep made them, ascending columns.
        self.hits.sort_by_key(|&(i, ..)| i);
        let mut err_of: Vec<(usize, f64)> = Vec::new();
        for run in self.hits.chunk_by(|x, y| x.0 == y.0) {
            let i = run[0].0;
            // A removed column's entry error, read as the row drops it; 0 when the row lacks it.
            err_of.clear();
            let (entries, errs) = (&mut w.row_entries[i], &mut w.row_err[i]);
            let mut keep = 0;
            for p in 0..entries.len() {
                let c = entries[p].0;
                if w.cols[c].is_none() && run.binary_search_by_key(&c, |h| h.1).is_ok() {
                    err_of.push((c, errs[p]));
                } else {
                    entries[keep] = entries[p];
                    errs[keep] = errs[p];
                    keep += 1;
                }
            }
            entries.truncate(keep);
            errs.truncate(keep);
            err_of.sort_unstable_by_key(|&(c, _)| c);
            for &(_, j, a, value) in run {
                let e_a = err_of
                    .binary_search_by_key(&j, |&(c, _)| c)
                    .map_or(0.0, |k| err_of[k].1);
                w.rhs_err[i] += value.abs() * e_a + UNIT_ROUNDOFF * (a * value).abs();
            }
        }
        w.refresh_singletons();
    }
}

fn remove_fixed_column(w: &mut Working, j: usize, value: f64) {
    #[cfg(feature = "presolve-profile")]
    xstar_probe::check_fixed(j, value, "remove_fixed_column");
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
        let e_a = w.remove_row_col(i, j);
        // the shift `a·value` carries the coefficient's bound (the value is taken as exact).
        w.rhs_err[i] += value.abs() * e_a + UNIT_ROUNDOFF * (a * value).abs();
        // `j` dies here, and these are exactly the live rows that held it.
        w.dirty_row(i);
    }
    w.refresh_singletons();
}

impl Working {
    /// Is column `j` an integer column under the MIP mode? Always `false` with the mode off.
    #[inline]
    fn is_int(&self, j: usize) -> bool {
        !self.int_col.is_empty() && self.int_col[j]
    }

    /// The lower bound presolve **reasons** with: the model's own bound, tightened by anything the
    /// implied layer derived.
    ///
    /// `LAYER` is a **const** parameter, not the runtime `impl_layer` flag, and deliberately so:
    /// this is read once per nonzero per pass in the hottest presolve loops, and a runtime test
    /// would leave the layer-off path carrying work it does not need. Monomorphized on `false` this
    /// is `self.col_lower[j]`, the plain instruction stream.
    // `LAYER` is a **const** parameter, not the runtime `impl_layer` flag, and deliberately so:
    // this is read once per nonzero per pass in the hottest presolve loops, and a runtime test
    // would leave the lever-OFF path carrying work the carry does not have — which a same-binary
    // ABBA is structurally blind to, because BOTH arms pay it and the ratio cancels. Monomorphized
    // on `false` this is `self.col_lower[j]`, the carry's exact instruction stream.
    #[inline]
    fn eff_lower<const LAYER: bool>(&self, j: usize) -> f64 {
        if LAYER {
            self.col_lower[j].max(self.impl_col_lower[j])
        } else {
            self.col_lower[j]
        }
    }

    /// The upper bound presolve **reasons** with — see [`Working::eff_lower`].
    #[inline]
    fn eff_upper<const LAYER: bool>(&self, j: usize) -> f64 {
        if LAYER {
            self.col_upper[j].min(self.impl_col_upper[j])
        } else {
            self.col_upper[j]
        }
    }

    /// Record a derived bound in the implied layer, sourced from row `src`. Keeps the tightest
    /// side seen; re-sourcing overwrites the provenance so the reset on row death stays exact.
    /// An integer column's pair is widened by `allow` before it is rounded inward, as
    /// [`tighten_col`] does.
    fn note_implied(&mut self, j: usize, lo: f64, hi: f64, allow: (f64, f64), src: usize) {
        let (lo, hi) = if self.is_int(j) {
            round_integer_bounds(lo - allow.0, hi + allow.1, self.int_tol)
        } else {
            (lo, hi)
        };
        if lo > self.impl_col_lower[j] {
            self.impl_col_lower[j] = lo;
            self.impl_src_lower[j] = src;
            self.row_impl_cols[src].push(j);
        }
        if hi < self.impl_col_upper[j] {
            self.impl_col_upper[j] = hi;
            self.impl_src_upper[j] = src;
            self.row_impl_cols[src].push(j);
        }
    }

    /// Forget every implied bound sourced from row `i` — called the moment the row leaves the
    /// model. Without this the layer would keep quoting a consequence of a constraint that is
    /// no longer there, and the implied-free predicate would drop a box nothing enforces.
    /// Runtime-checked rather than const-generic on purpose: this fires once per ROW REMOVAL, not
    /// per nonzero per pass, so it is O(rows) over the whole fixpoint — far off the hot path, and
    /// making it const would force every row-dropping helper to be monomorphized for no measurable
    /// gain.
    fn forget_implied_from(&mut self, i: usize) {
        if !self.impl_layer {
            return;
        }
        let cols = std::mem::take(&mut self.row_impl_cols[i]);
        for j in cols {
            if self.impl_src_lower[j] == i {
                self.impl_col_lower[j] = f64::NEG_INFINITY;
                self.impl_src_lower[j] = usize::MAX;
            }
            if self.impl_src_upper[j] == i {
                self.impl_col_upper[j] = f64::INFINITY;
                self.impl_src_upper[j] = usize::MAX;
            }
        }
    }

    /// Forget both implied sides of column `j` — for a column whose identity changes (the
    /// duplicate-column merge replaces `x_j` by the combined direction `z`) or disappears.
    fn forget_implied_col(&mut self, j: usize) {
        if !self.impl_layer {
            return;
        }
        self.impl_col_lower[j] = f64::NEG_INFINITY;
        self.impl_col_upper[j] = f64::INFINITY;
        self.impl_src_lower[j] = usize::MAX;
        self.impl_src_upper[j] = usize::MAX;
    }

    /// Remove column `col`'s entry from row `i`'s CSR list and its aligned error bound, returning
    /// that bound (`0.0` when the column was not present). The one removal path for
    /// [`Working::row_entries`] — every caller that used to `retain` goes through here so
    /// [`Working::row_err`] cannot drift out of alignment.
    /// Replace column `src`'s cost on column `k` by `−factor` times it — `col_obj[k] −=
    /// col_obj[src]·factor` — and carry the result's error bound: the source cost's bound times
    /// `|factor|`, the factor's bound (`factor_err`) times the source cost, and the rounding of the
    /// product and the sum ([`ERR_ZERO_FACTOR`]).
    fn transfer_cost(&mut self, k: usize, src: usize, factor: f64, factor_err: f64) {
        let c = self.col_obj[src];
        let delta = c * factor;
        self.col_obj[k] -= delta;
        self.obj_err[k] += self.obj_err[src] * factor.abs()
            + c.abs() * factor_err
            + UNIT_ROUNDOFF * (delta.abs() + self.col_obj[k].abs());
    }

    fn remove_row_col(&mut self, i: usize, col: usize) -> f64 {
        match self.row_entries[i].iter().position(|&(c, _)| c == col) {
            Some(p) => {
                self.row_entries[i].remove(p);
                let e = self.row_err[i].remove(p);
                debug_assert!(
                    !self.row_entries[i].iter().any(|&(c, _)| c == col),
                    "row {i} held column {col} more than once"
                );
                e
            }
            None => 0.0,
        }
    }

    /// The running error bound of column `col`'s coefficient in row `i` (`0.0` if absent).
    fn row_col_err(&self, i: usize, col: usize) -> f64 {
        self.row_entries[i]
            .iter()
            .position(|&(c, _)| c == col)
            .map_or(0.0, |p| self.row_err[i][p])
    }

    /// Recompute one row's cached singleton entry from the live state.
    ///
    /// A singleton row (`row_nnz == 1`) has exactly one live entry. Read it straight from the
    /// maintained `row_entries` CSR (co-maintained with `cols` at every mutation site) instead of
    /// scanning every column's entries. A substituted column is set to `None` without eagerly
    /// purging its stale entries from `row_entries`, so filter by live column; for a singleton row
    /// exactly one entry survives and its recorded `(col, coeff)` is unique — bit-identical to the
    /// old full column scan. battle-map.
    #[inline]
    fn recompute_singleton(&mut self, i: usize) {
        debug_assert_eq!(
            self.row_entries[i].len(),
            self.row_err[i].len(),
            "row {i}: the error bounds drifted out of alignment with the entries"
        );
        self.row_singleton[i] = if self.row_alive[i] && self.row_nnz[i] == 1 {
            self.row_entries[i]
                .iter()
                .copied()
                .find(|&(j, _)| self.cols[j].is_some())
        } else {
            None
        };
    }

    /// Mark row `i`'s cached singleton entry stale. Called by **every** structural mutation —
    /// a change to `row_alive`, `row_nnz`, or `row_entries` (including a coefficient rewrite,
    /// because the cache stores the coefficient), and by a column death for every row that held
    /// the column.
    ///
    /// Collapses a run of marks for the same row, which is the shape the substitution fold makes:
    /// it folds every dep into one row before moving to the next, so without this the list would
    /// grow as `touched_rows × deps` and could exceed `m` on a short, wide model — turning the
    /// incremental refresh back into something the full walk could beat. Only consecutive
    /// duplicates are dropped; the rest are harmless, since a recompute is idempotent.
    #[inline]
    fn dirty_row(&mut self, i: usize) {
        if self.singleton_dirty.last() != Some(&i) {
            self.singleton_dirty.push(i);
        }
        self.bump_act_gen();
    }

    /// The model changed under the certificate cache (a row mutated, a column bound moved).
    fn bump_act_gen(&self) {
        self.act_gen.set(self.act_gen.get().wrapping_add(1));
    }

    /// Invalidate the dual box's per-column infinite-contribution counts. Called from exactly the
    /// places that can change them: a dropped row, a row bound crossing the finite/infinite line,
    /// and a column leaving the model. Conservative by construction — a spurious bump costs a
    /// rebuild, a missed one would silently move the pin set.
    fn bump_row_type_gen(&self) {
        self.row_type_gen
            .set(self.row_type_gen.get().wrapping_add(1));
    }

    /// Row `k`'s activity over its live members' model boxes, from the cache when the model has
    /// not moved since it was built, else summed once and cached.
    fn row_activity_model(&self, k: usize) -> RowActivity {
        let generation = self.act_gen.get();
        {
            let cache = self.row_act_cache.borrow();
            if cache[k].0 == generation {
                return cache[k].1;
            }
        }
        let act = RowActivity::of_model_row(self, k);
        self.row_act_cache.borrow_mut()[k] = (generation, act);
        act
    }

    /// Bring `row_singleton` up to date —: only the rows a mutation touched since the last
    /// refresh, not all `m`.
    fn refresh_singletons(&mut self) {
        // Drained into a local so `recompute_singleton` can take `&mut self`; the allocation is
        // handed back so the fixpoint never reallocates it.
        let mut dirty = std::mem::take(&mut self.singleton_dirty);
        for &i in &dirty {
            self.recompute_singleton(i);
        }
        dirty.clear();
        self.singleton_dirty = dirty;
        #[cfg(debug_assertions)]
        self.assert_singletons_exact();
    }

    /// Recompute every row — the one-time build at fixpoint entry, where there is no prior state
    /// to be incremental against.
    fn refresh_singletons_all(&mut self) {
        for i in 0..self.row_singleton.len() {
            self.recompute_singleton(i);
        }
        self.singleton_dirty.clear();
    }

    /// **The identity check.** After a refresh the cache must equal what a full recompute would
    /// have produced at that moment; a mutation site that forgets to [`Working::dirty_row`] is
    /// exactly what would break that, so it is checked against a full recompute on every refresh in
    /// a debug build. Debug-only: this is `O(m)` per call, i.e. the very cost the incremental cache
    /// removes.
    // **The identity gate.** After a refresh the cache must equal what the carry's full
    // recompute would have produced at that moment; a mutation site that forgets to
    // [`Working::dirty_row`] is exactly what would break that, so it is checked against a full
    // recompute on every refresh in a debug build. Debug-only: this is `O(m)` per call, i.e. the
    // very cost the lever removes.
    #[cfg(debug_assertions)]
    fn assert_singletons_exact(&self) {
        for i in 0..self.row_singleton.len() {
            let expect = if self.row_alive[i] && self.row_nnz[i] == 1 {
                self.row_entries[i]
                    .iter()
                    .copied()
                    .find(|&(j, _)| self.cols[j].is_some())
            } else {
                None
            };
            // The carry's own invariant, kept at the carry's coverage (every row, every refresh):
            // a live singleton row must have exactly one surviving entry to cache.
            assert!(
                self.row_nnz[i] != 1 || !self.row_alive[i] || expect.is_some(),
                "singleton row {i} has no live entry in row_entries",
            );
            assert_eq!(
                self.row_singleton[i], expect,
                ": row {i}'s singleton cache diverged from a full recompute — a structural \
                 mutation reached it without calling `dirty_row`",
            );
        }
    }
}

/// Build a fresh CSC [`Model`] from the surviving rows and columns of `w`. Uses
/// `w.col_obj` (adjusted during substitution) and `w.obj_offset` for the objective.
fn emit(orig: &Model, w: &Working) -> (Model, Vec<usize>) {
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
    // Carry each surviving column's declared integrality through the remap. Outside the MIP mode
    // the presolve ignores integrality, so the label is faithful only for a column kept 1:1. In the
    // MIP mode every reduction preserves the integer points, and an integer column that absorbed a
    // continuous twin is relabelled continuous, since it now stands for a continuous sum.
    let mut col_type = Vec::with_capacity(new_n);

    for (new_j, &old_j) in kept_cols.iter().enumerate() {
        obj.push(w.col_obj[old_j]); // use adjusted objective coefficient
        col_lower.push(w.col_lower[old_j]);
        col_upper.push(w.col_upper[old_j]);
        col_names.push(orig.col_names[old_j].clone());
        let declared = orig.col_type.get(old_j).copied().unwrap_or_default();
        col_type.push(
            if declared.is_integer() && !w.int_col.is_empty() && !w.int_col[old_j] {
                VarType::Continuous
            } else {
                declared
            },
        );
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

    let model = Model {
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
        col_type,
        col_names,
        row_names,
    };
    (model, kept_cols)
}

/// An infeasible verdict that still reports how many rows the dual pin had converted before the
/// contradiction was found — so [`run_default`]'s fallback, and the gate that watches it, can tell
/// "infeasible with a pin in play" from "infeasible on a model the pin never touched".
fn infeasible_after(orig_num_cols: usize, pinned_rows: u32) -> PresolveResult {
    PresolveResult {
        pinned_rows,
        ..infeasible(orig_num_cols)
    }
}

fn infeasible(orig_num_cols: usize) -> PresolveResult {
    PresolveResult {
        status: PresolveStatus::Infeasible,
        model: Model::default(),
        reductions: Reductions::identity(orig_num_cols),
        passes: 0,
        pinned_rows: 0,
        pin_fallback: false,
        per_side_pivots: 0,
        dominated_columns: 0,
        free_singletons: 0,
        probed_columns: 0,
        dominated_twins: 0,
        equation_singletons: 0,
        cancelled_rows: 0,
        lock_pinned_rows: 0,
        implied_rows: 0,
        dominated_pairs: 0,
    }
}

#[cfg(test)]
mod tests {
    /// A sweep that fixes most columns of dense rows gives the column-by-column removal's
    /// presolved model and reduction log bit for bit: the same row sides, error bounds, entries
    /// and entry order.
    #[test]
    fn the_fixed_column_sweep_matches_the_column_by_column_removal() {
        use super::{COLUMN_BY_COLUMN, DefaultPresolve, Presolver};
        use crate::model::ModelBuilder;
        let (m, n) = (12, 300);
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut b = ModelBuilder::new();
        let cols: Vec<_> = (0..n)
            .map(|j| {
                // Two in three columns are fixed, at a value with a fraction.
                let (lo, hi) = if j % 3 == 0 {
                    (0.0, 4.0)
                } else {
                    let v = (next() * 8.0 - 4.0) * 1.37;
                    (v, v)
                };
                b.add_var(format!("x{j}"), next() - 0.5, lo, hi)
            })
            .collect();
        for i in 0..m {
            let row: Vec<_> = cols.iter().map(|&c| (c, next() * 6.0 - 3.0)).collect();
            b.add_constraint(format!("r{i}"), &row, -50.0 - next(), 50.0 + next());
        }
        let lp = b.build().unwrap();
        let presolve = |by_column: bool| {
            COLUMN_BY_COLUMN.with(|c| c.set(by_column));
            let r = DefaultPresolve::shipped().presolve(&lp);
            COLUMN_BY_COLUMN.with(|c| c.set(false));
            format!("{:?} {:?} {:?}", r.status, r.model, r.reductions)
        };
        let swept = presolve(false);
        assert!(swept.contains("Fixed"), "the sweep fixed columns");
        assert_eq!(swept, presolve(true));
    }

    /// at the arithmetic: three `1e17`-class members retightened to 16 inside one visit
    /// must leave the fourth member's residual at `−48`, not `0`. Built directly on
    /// [`RowActivity`] so the test pins the primitive, not the rule around it.
    /// `reduced_columns` maps a surviving column to its reduced index, and gives `None` for a
    /// removed column and for a kept column a twin was merged into.
    #[test]
    fn reduced_columns_map_only_unchanged_survivors() {
        use super::{Reduction, Reductions};
        let log = Reductions {
            orig_num_cols: 5,
            kept_cols: vec![0, 2, 4],
            steps: vec![
                Reduction::Fixed {
                    orig_col: 1,
                    value: 0.0,
                },
                Reduction::Merged {
                    orig_col: 3,
                    kept_orig_col: 2,
                    scale: 1.0,
                    kept_lo: 0.0,
                    kept_hi: 1.0,
                    twin_lo: 0.0,
                    twin_hi: 1.0,
                    kept_int: true,
                    twin_int: true,
                },
            ],
            mip_mode: false,
        };
        assert_eq!(
            log.reduced_columns(),
            vec![Some(0), None, None, None, Some(2)]
        );
    }

    #[test]
    fn row_activity_retighten_keeps_the_small_residual() {
        use super::{Compensated, RowActivity};
        let huge = [
            134_583_087_597_579_820.0,
            14_935_895_571_669_580.0,
            1_148_880_016_076_900_900.0,
        ];
        let mut act = RowActivity {
            fin_min: Compensated::default(),
            fin_max: Compensated::default(),
            inf_min: 0,
            inf_max: 0,
        };
        // Row: −x1 − x2 − x3 + x4 = 0 with x1..x3 ∈ [0, huge], x4 ∈ [0, 16] — as `of` would build it.
        for h in huge {
            act.fin_min.add(-h);
            act.fin_max.add(0.0);
        }
        act.fin_min.add(0.0);
        act.fin_max.add(16.0);
        for h in huge {
            act.retighten(-1.0, (0.0, h), (0.0, 16.0));
        }
        let (rest_min, rest_max) = act.residual(1.0, 0.0, 16.0);
        assert!(
            (rest_min + 48.0).abs() < 1e-9,
            "rest_min {rest_min} (the carry read 0)"
        );
        assert!((rest_max - 0.0).abs() < 1e-9, "rest_max {rest_max}");
    }

    use super::*;

    // **ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)) + ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) faithfulness pin.** The shipped compiled default presolver
    // ([`DefaultPresolve::shipped`], run by `solve_with_presolve` and the CLI's bare `lp.simplex.presolve.mode = "on"`)
    // MUST equal the exact shipped config —
    // `lp.simplex.presolve.mode = "on"` with `lp.simplex.presolve.aggregator.fill_cap = 10`, no `lp.simplex.presolve.aggregator.row_fill`, `lp.simplex.presolve.multi_sub`
    // and `lp.simplex.presolve.implied.lone_infinite = "on"`, i.e. aggregator on at the field's fill discipline
    // (ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's): net-fill cap 10, no per-row cap, lone-infinite implied bounds),
    // multi-substitution on, **no keep-gate** (ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) retired the 0.20 bar), implied layer
    // **Off** (the Admit half was reverted — wrong optimum on sierra/d2q06c). If any
    // field drifts, the compiled default no longer matches the number we ship and report — the
    // whole point of pinning the standing to the default (ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))).
    #[test]
    fn shipped_default_matches_measured_b_arm() {
        let s = DefaultPresolve::shipped();
        assert!(s.aggregator, "shipped default must enable the aggregator");
        // ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the
        // aggregator's fill discipline is the field's) — a net cap of 10 (HiGHS's
        // default substitution fill-in limit) and no per-row cap (HiGHS keeps none); the lone
        // unbounded member's implied bound is recorded in the layer.
        assert_eq!(
            s.fill.cap, 10,
            "net-fill cap = --set lp.simplex.presolve.aggregator.fill_cap=10"
        );
        assert_eq!(
            s.fill.max_row_fill,
            usize::MAX,
            "no per-row fill cap (--set lp.simplex.presolve.aggregator.row_fill=20 is the pre-flip carry)"
        );
        assert!(
            s.implied_lone_infinite,
            "lone-infinite implied bounds on (--set lp.simplex.presolve.implied.lone_infinite=off is the pre-flip carry)"
        );
        assert!(
            s.multi_substitution,
            "multi-substitution on (--set lp.simplex.presolve.multi_sub=true)"
        );
        assert_eq!(
            s.aggregator_row_gate, None,
            "ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day): the keep-gate is retired — the aggressive pass is kept ungated"
        );
        assert_eq!(
            s.implied_layer,
            ImpliedLayer::Admit,
            "ADR 0072 (the certified implied-bound layer and the layer-fed dual pin are the shipped presolve default): \
             the layer ships `Admit`, every admission certified at use"
        );
        assert!(
            s.revert_multi_sub,
            "revert arm drains multi-substitution (flip)"
        );
        assert!(s.parallel_rows, "parallel-row merge on (flip)");
        assert!(
            s.dual_pin,
            "ADR 0072 (the certified implied-bound layer and the layer-fed dual pin are the shipped presolve default): \
             the dual pin ships ON — it is the link that turns a strictly signed row dual into an equation"
        );
        assert!(
            s.fill.doubleton_uncapped,
            "ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default): the doubleton exemption (HiGHS rule 9) ships ON; \
             --set lp.simplex.presolve.doubleton_fill_cap=true is the pre-flip carry"
        );
    }

    /// **regression.** One `presolve()` can span several `run_default_impl` runs (here the
    /// gate's aggressive → REVERT pair), and the profiling accumulators must span ALL of them:
    /// the per-run reset used to wipe the aggressive run's counters, so a REVERT-path solve
    /// reported `cands_scanned=0` beside a 74%-of-wall `e2-choose` (eil33-2, the census).
    ///
    /// The fixture is `presolve_agg_gate_30.rs`'s proven-firing shape: `x + y + z = 6` with `x`
    /// free (the aggressive run substitutes through the L=3 equality; the strict revert run's
    /// doubleton-only scan never calls the pivot chooser at all, so its counter contribution is
    /// zero), plus `2x + y ≤ 10`. The gate threshold is **1.01** — a row-reduction fraction can
    /// never reach it, so the REVERT run happens unconditionally. (First cut used 0.99 and the
    /// aggressive fixpoint reduced the model to zero rows — achieved 1.0 KEPT the aggressive
    /// result, the second run never ran, and the test passed against the unfixed per-run reset.)
    #[cfg(feature = "presolve-profile")]
    #[test]
    fn profile_counters_span_every_run_of_one_presolve() {
        let inf = f64::INFINITY;
        let lp = Model {
            name: "pprof-1578".into(),
            sense: Sense::Minimize,
            obj: vec![1.0, 1.0, 1.0],
            obj_offset: 0.0,
            // Columns x, y, z over rows {x+y+z=6, 2x+y<=10} in CSC.
            col_ptr: vec![0, 2, 4, 5],
            row_idx: vec![0, 1, 0, 1, 0],
            val: vec![1.0, 2.0, 1.0, 1.0, 1.0],
            col_lower: vec![-inf, 0.0, 0.0],
            col_upper: vec![inf, inf, inf],
            row_lower: vec![6.0, -inf],
            row_upper: vec![6.0, 10.0],
            col_type: Vec::new(),
            col_names: vec!["x".into(), "y".into(), "z".into()],
            row_names: vec!["eq".into(), "ineq".into()],
        };
        let p = DefaultPresolve::with_aggregator_fill(5, 20)
            .multi_substitution(true)
            .aggregator_row_gate(Some(1.01));
        let res = p.presolve(&lp);
        assert_eq!(res.status, PresolveStatus::Reduced, "fixture must reduce");

        let c = pprof::counts_snapshot();
        // The aggressive (first) run scanned the L=3 equality and chose the free pivot; those
        // counts must still be visible after the strict REVERT run, which never reaches the
        // chooser. Unfixed, the revert run's reset zeroed all three.
        assert!(
            c.eq_rows > 0,
            "the aggressive run's eq_rows must survive the revert run"
        );
        assert!(
            c.cands >= 3,
            "all three candidates of the L=3 row must be counted, got {}",
            c.cands
        );
        assert!(
            c.cands_scanned > 0,
            "the free pivot reached the fill scan in the aggressive run — its count must survive"
        );
        assert!(
            c.rowlocal_calls > 0,
            "the bounded candidates ran the row-local implied-free derivation — must survive"
        );
        // The counters must describe the pass the timers time: a non-zero `e2-choose` without a
        // single counted candidate is exactly the report shape.
        let parent = pprof::elapsed_ns("e-substitute");
        let child = pprof::elapsed_ns("e2-choose");
        assert!(child > 0, "the chooser ran, so its timer must be non-zero");
        assert!(
            parent >= child,
            "e-substitute wraps e2-choose across every run: parent {parent}ns < child {child}ns"
        );
    }
}
