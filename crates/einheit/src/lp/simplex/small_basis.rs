//! **The small-basis child** — a warm re-solve carried onto the model's LP dual
//! (`Options::reopt_dual_form`, the persistent handle only).
//!
//! On a tall model (rows several times columns) the column-form dual simplex pays `O(m)` on every
//! pivot whatever the factorization holds: the steepest-edge `τ` solve's result is dense and the
//! `x_B` fold, the weight update and the flip fold walk it. The standard answer is a basis the size
//! of the **column** count — a row representation of the simplex, or solving the dual — and this
//! module is that answer for a dive's children.
//!
//! The child is solved on the dual form ([`dual_form`]): one equality row per primal column, a
//! column `y±_i` per finite row bound (a free `y_i` for an equality), a column `z±_j` per finite
//! column bound (a free `s_j` for a fixed column). A primal **bound** change is a **cost** change
//! there (`−l_j` on `z⁺_j`, `u_j` on `z⁻_j`), so the parent's dual-form basis stays primal feasible
//! and the child is a primal simplex phase 2 from it — the mirror of the shipped child's dual
//! re-solve, on a basis of `n` rows. Cold solves on the dual form take several times the warm
//! child's pivots, so they are not this mechanism.
//!
//! **The basis map** is complementary slackness, statement to statement, no numbers involved: a
//! primal column nonbasic at its lower bound is `z⁺_j` basic (at its upper, `z⁻_j`; a fixed
//! column, `s_j`); a primal row binding at its lower bound is `y⁺_i` basic (at its upper, `y⁻_i`;
//! an equality, `y_i`); a basic primal column or a slack row leaves its dual columns nonbasic at
//! zero. That is exactly `n` basics whenever every nonbasic primal variable sits at a finite
//! bound: `(n − #basic columns) + (m − #basic slacks) = n`. A free nonbasic column has no `z`, so
//! its dual row's fixed logical takes the seat. The map back inverts this, reading the dual form's
//! final statement; `x` comes off the dual form's row duals (`x = −w`, [`DualForm::map_back`]).
//!
//! **What falls back to the shipped child**, per node and observably (`Solution::reopt_form`):
//! a bound change that makes an infinite bound finite (the dual form has no column for it), a
//! parent statement the map cannot seat with exactly `n` basics, a restore that factorizes
//! singular, a dual-form `Infeasible` (primal infeasible *or* unbounded — the dual form cannot
//! tell), and a map back that does not yield exactly `m` primal basics.
//!
//! The child prices from maintained reduced costs (`Options::primal_price_maintained`): the default
//! primal driver recomputes every reduced cost and BTRANs twice per pivot, three passes the size of
//! the wide dual form, and on a tall model that is most of the pivot.
// On a tall model (rows several times columns) the column-form dual simplex pays `O(m)` on every
// pivot whatever the factorization holds: the steepest-edge `τ` solve's result is dense and the
// `x_B` fold, the weight update and the flip fold walk it. The field's answer on those cells is
// a basis the size of the **column** count — SoPlex's row representation, GLOP's dualizer — and
// this module is that answer for a dive's children, where the standing's node cells score.
// The child is solved on the dual form ([`dual_form`]): one equality row per primal column, a
// column `y±_i` per finite row bound (a free `y_i` for an equality), a column `z±_j` per finite
// column bound (a free `s_j` for a fixed column). A primal **bound** change is a **cost** change
// there (`−l_j` on `z⁺_j`, `u_j` on `z⁻_j`), so the parent's dual-form basis stays primal
// feasible and the child is a primal simplex phase 2 from it — the mirror of the shipped child's
// dual re-solve, on a basis of `n` rows. Cold solves on the dual form are not this lever: measured
// 5–30x the warm child's pivots (the 2026-09-18 tall-cells read).
//
// The child prices from maintained reduced costs (`Options::primal_price_maintained`): the
// carry's primal driver recomputes every reduced cost and BTRANs twice per pivot, three passes
// the size of the wide dual form, and that was the whole pivot on the tall dives (increment 1 of
// the 2026-09-18 small-basis-child experiment: 0.98 ms a pivot on sorrell3's form against the
// dual driver's 0.095).

use super::dualize::{DualCol, DualForm, dual_form};
use super::*;
use crate::lp::dual_phase1::CostShiftPhase1;
use crate::lp::dual_ratio_test::DualTextbookRatio;
use crate::lp::solution::{BasisStatus, ReoptForm};

/// The dual form held across a dive's children, with the index maps the basis carry needs.
pub(super) struct DualDive {
    form: DualForm,
    /// Primal dimensions the form was built for.
    n: usize,
    m: usize,
    /// Per primal column: its `z⁺_j`, `z⁻_j`, `s_j` column in the dual form, when it has one.
    zp: Vec<Option<usize>>,
    zm: Vec<Option<usize>>,
    sfree: Vec<Option<usize>>,
    /// Per primal row: its `y⁺_i`, `y⁻_i`, free `y_i` column, when it has one.
    yp: Vec<Option<usize>>,
    ym: Vec<Option<usize>>,
    yfree: Vec<Option<usize>>,
    /// The root's column bounds, what the dual form's costs read when no child bound is applied.
    root_lo: Vec<f64>,
    root_hi: Vec<f64>,
    /// The columns whose costs the previous child moved off the root's, reset before the next.
    dirty: Vec<usize>,
    /// The `z⁺_j`/`z⁻_j` pairs as the primal driver's pair map (`PrimalSimplex::pair`), handed to
    /// the solver on a fresh seed and carried on the persisted parts after.
    pairs: Vec<u32>,
    /// The default cost-perturbation base, computed from the primal as the default computes it
    /// (`PERTURB_SCALE · base_cost`, the cost damped and capped by the boxed share; the multiplier
    /// applied at the child); the dual-form child perturbs its right-hand sides by it.
    // The carry's cost-perturbation base, computed from the primal as the carry computes it
    // (`PERTURB_SCALE · base_cost`, the cost damped and capped by the boxed share; the
    // multiplier applied at the child); the dual-form child perturbs its right-hand sides by it.
    perturb_base: f64,
    /// The dual-form solver's parts left by the previous child, the next child's fast path.
    persist: Option<Persist>,
    /// Children this dive solved on the dual form, and children handed back to the shipped
    /// child.
    pub(super) children: u64,
    pub(super) fallbacks: u64,
}

impl DualDive {
    /// Build the dual form of `lp` and index its columns by the primal variable each prices.
    pub(super) fn new(lp: &Model) -> Self {
        let form = dual_form(lp);
        let n = lp.num_cols();
        let m = lp.num_rows();
        let mut zp = vec![None; n];
        let mut zm = vec![None; n];
        let mut sfree = vec![None; n];
        let mut yp = vec![None; m];
        let mut ym = vec![None; m];
        let mut yfree = vec![None; m];
        for (k, kind) in form.cols.iter().enumerate() {
            match *kind {
                DualCol::RowFree(i) => yfree[i] = Some(k),
                DualCol::RowPlus(i) => yp[i] = Some(k),
                DualCol::RowMinus(i) => ym[i] = Some(k),
                DualCol::BoundPlus(j) => zp[j] = Some(k),
                DualCol::BoundMinus(j) => zm[j] = Some(k),
                DualCol::ColFree(j) => sfree[j] = Some(k),
            }
        }
        let ntot = form.lp.num_cols() + form.lp.num_rows();
        let mut pairs = vec![u32::MAX; ntot];
        for j in 0..n {
            if let (Some(p), Some(q)) = (zp[j], zm[j]) {
                pairs[p] = q as u32;
                pairs[q] = p as u32;
            }
        }
        let perturb_base = {
            let max_abs_cost = lp.obj.iter().fold(0.0f64, |acc, &c| acc.max(c.abs()));
            let mut base_cost = max_abs_cost;
            if base_cost > 100.0 {
                base_cost = base_cost.sqrt().sqrt();
            }
            let boxed = lp
                .col_lower
                .iter()
                .zip(&lp.col_upper)
                .chain(lp.row_lower.iter().zip(&lp.row_upper))
                .filter(|(lo, hi)| lo.is_finite() && hi.is_finite())
                .count();
            if (boxed as f64) < 0.01 * (n + m).max(1) as f64 {
                base_cost = base_cost.min(1.0);
            }
            PERTURB_SCALE * base_cost
        };
        Self {
            form,
            n,
            m,
            zp,
            zm,
            sfree,
            yp,
            ym,
            yfree,
            perturb_base,
            root_lo: lp.col_lower.clone(),
            root_hi: lp.col_upper.clone(),
            dirty: Vec::new(),
            pairs,
            persist: None,
            children: 0,
            fallbacks: 0,
        }
    }

    /// The work building this dive's dual form took, in [`Solution::work`]'s units: the form's
    /// matrix entries and its rows and columns, each written once. The route's race charges it to
    /// the dual arm.
    pub(super) fn build_work(&self) -> u64 {
        let lp = &self.form.lp;
        (lp.nnz() + lp.num_rows() + lp.num_cols()) as u64
    }

    /// Solve the child under `warm`'s node bounds on the dual form from `warm.basis`. `None` when
    /// this node cannot be carried on the dual form; the caller then runs the shipped child. A
    /// `work_cap` (the route's race round) stops the child at the first loop top past that much
    /// work ([`Solution::work`]).
    pub(super) fn reoptimize(
        &mut self,
        lp: &Model,
        warm: &WarmStart,
        opts: &Options,
        root_edge_weight: &[f64],
        work_cap: Option<u64>,
    ) -> Option<Solution> {
        debug_assert_eq!(lp.num_cols(), self.n);
        debug_assert_eq!(lp.num_rows(), self.m);
        if self.m == 0 || warm.basis.len() != self.n + self.m {
            return self.fall_back();
        }
        // 1. The node's bounds as the dual form's costs.
        if !self.apply_bounds(warm.bound_changes) {
            return self.fall_back();
        }
        // 2. The parent's statement, carried onto the dual form.
        let Some(dual_statement) = self.dual_statement(warm.basis) else {
            return self.fall_back();
        };
        // 3. The child: a primal simplex on the dual form from that statement.
        self.run_child(
            lp,
            warm,
            opts,
            &dual_statement,
            root_edge_weight,
            true,
            work_cap,
        )
    }

    /// The root on the dual form: the model's slack basis with every structural at the bound its
    /// minimisation cost favours (the shipped root's own start) mapped onto the form — one `z`
    /// column per dual row, primal feasible there by construction — and the maintained primal
    /// loop from it, so no phase 1 runs. A structural whose favoured bound is infinite sits at
    /// its finite one (the form is then primal infeasible on that row and the loop's own phase 1
    /// repairs it); a free structural has no `z` and its row's logical takes the seat. `None`
    /// when the statement does not seat or the dual form cannot classify the result.
    pub(super) fn solve_root(&mut self, lp: &Model, opts: &Options) -> Option<Solution> {
        debug_assert_eq!(lp.num_cols(), self.n);
        debug_assert_eq!(lp.num_rows(), self.m);
        if self.m == 0 || self.n == 0 {
            return None;
        }
        let maximize = lp.sense == Sense::Maximize;
        let mut statement = vec![BasisStatus::Basic; self.n + self.m];
        for (j, seat) in statement.iter_mut().enumerate().take(self.n) {
            let cost = if maximize { -lp.obj[j] } else { lp.obj[j] };
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            *seat = match (cost >= 0.0, lo.is_finite(), hi.is_finite()) {
                (true, true, _) | (false, true, false) => BasisStatus::NonbasicLower,
                (false, _, true) | (true, false, true) => BasisStatus::NonbasicUpper,
                (_, false, false) => BasisStatus::NonbasicFree,
            };
        }
        if !self.apply_bounds(&[]) {
            return None;
        }
        let dual_statement = self.dual_statement(&statement)?;
        let warm = WarmStart {
            basis: &statement,
            bound_changes: &[],
        };
        self.run_child(lp, &warm, opts, &dual_statement, &[], true, None)
    }

    /// Re-enter the child the last call left at its iteration limit, on the basis it stopped
    /// at (the persisted parts' own statement, so nothing is restored or refactorized), under
    /// `opts.max_iters` more pivots and at most `work_cap` more work. The node's bounds are
    /// already on the form. `None` when there is nothing to resume — the caller then continues
    /// on the shipped child.
    pub(super) fn resume(
        &mut self,
        lp: &Model,
        warm: &WarmStart,
        opts: &Options,
        work_cap: Option<u64>,
    ) -> Option<Solution> {
        let statement: Vec<BasisStatus> = self
            .persist
            .as_ref()?
            .parts
            .status
            .iter()
            .map(|s| match s {
                VarStatus::Basic => BasisStatus::Basic,
                VarStatus::Nonbasic(NonbasicAt::Lower) => BasisStatus::NonbasicLower,
                VarStatus::Nonbasic(NonbasicAt::Upper) => BasisStatus::NonbasicUpper,
                VarStatus::Nonbasic(NonbasicAt::Zero) => BasisStatus::NonbasicFree,
            })
            .collect();
        self.run_child(lp, warm, opts, &statement, &[], false, work_cap)
    }

    /// One entry of the dual-form child from `dual_statement`: the solver from the persisted
    /// parts (or fresh, seeded), the maintained primal loop, and the result mapped back onto the
    /// primal. `first` counts the entry as a child; a resumed entry does not. `work_cap` stops
    /// the loop at the first loop top past that much work.
    #[allow(clippy::too_many_arguments)]
    fn run_child(
        &mut self,
        lp: &Model,
        warm: &WarmStart,
        opts: &Options,
        dual_statement: &[BasisStatus],
        root_edge_weight: &[f64],
        first: bool,
        work_cap: Option<u64>,
    ) -> Option<Solution> {
        let child_opts = Options {
            driver: Driver::Primal,
            primal_price_maintained: true,
            primal_long_step: opts.reopt_dual_long_step,
            primal_inherit_weights: opts.reopt_dual_inherit_weights,
            primal_rhs_perturb_base: if opts.reopt_dual_perturb {
                opts.dual.perturb_multiplier * self.perturb_base
            } else {
                0.0
            },
            primal_steepest_edge: opts.reopt_dual_steepest_edge,
            ..opts.clone()
        };
        let dual_ntot = self.form.lp.num_cols() + self.form.lp.num_rows();
        let (seed, fresh) = match self.persist.take() {
            Some(p) if p.parts.status.len() == dual_ntot => {
                (SolverSeed::Persisted(Box::new(p)), false)
            }
            _ => (
                SolverSeed::Fresh(Box::new(SparseLu::new(self.form.lp.num_rows()))),
                true,
            ),
        };
        let mut solver = Solver::build(
            &self.form.lp,
            &child_opts,
            seed,
            Box::new(Devex::new()),
            child_opts.primal_ratio_test.rule(),
            Box::new(Serial),
            DualCaps::of::<DualTextbookRatio, CostShiftPhase1>(NativePricer::Dantzig).into(),
        );
        // the pair map serves the long step and the perturbation alike: which basics are one of a
        // `z±` pair is what both read.
        if fresh && (child_opts.primal_long_step || child_opts.primal_rhs_perturb_base > 0.0) {
            solver.set_primal_pairs(self.pairs.clone());
        }
        if child_opts.primal_steepest_edge {
            // the mirror's frame: the norm over the basic positions the `y` columns hold is the
            // primal's dual steepest-edge weight, so the child prices as the shipped child does.
            // The mask is not persisted; the seed is, so it is written on the fresh solver only.
            solver.set_primal_pse_mask(self.y_mask());
            if fresh {
                let seed = if opts.reopt_dual_steepest_unit_seed {
                    vec![1.0; dual_ntot]
                } else {
                    self.seed_pse_weights(root_edge_weight)
                };
                solver.set_primal_pse_weights(seed);
            }
        }
        solver.core.work_cap = work_cap.unwrap_or(u64::MAX);
        let (dsol, persist) = solver.warm_run_primal_persist(dual_statement);
        let restore_abandoned = dsol.warm_restart_abandoned;
        self.persist = Some(persist);
        if restore_abandoned {
            // the carried statement did not factor: not a dual-form basis we can stand on.
            self.persist = None;
            return self.fall_back();
        }
        // 4. Back onto the primal.
        let out = match dsol.status {
            Status::Optimal => {
                let dual_statement_out = dsol.var_status.clone();
                let mut sol = self.form.map_back(lp, dsol);
                let Some((var_status, basic_vars)) = self.primal_statement(
                    &dual_statement_out,
                    &sol.x,
                    lp,
                    warm.bound_changes,
                    opts.feasibility_tol,
                ) else {
                    self.persist = None;
                    return self.fall_back();
                };
                sol.var_status = var_status;
                sol.basic_vars = basic_vars;
                // the map back walks the form's columns and the primal's variables once each.
                sol.work += (self.form.lp.num_cols() + self.n + self.m) as u64;
                sol
            }
            // a dual `Unbounded` is a primal `Infeasible` (the node is pruned); the dual form's
            // counts stand.
            Status::Unbounded => {
                let mut sol = dsol;
                sol.status = Status::Infeasible;
                sol.objective = f64::NAN;
                sol.x = Vec::new();
                sol.row_duals = Vec::new();
                sol.var_status = Vec::new();
                sol.basic_vars = Vec::new();
                sol
            }
            // primal infeasible or unbounded — the dual form cannot say which; the shipped child
            // can.
            Status::Infeasible => {
                self.persist = None;
                return self.fall_back();
            }
            Status::IterationLimit => {
                let mut sol = dsol;
                sol.x = Vec::new();
                sol.row_duals = Vec::new();
                sol.var_status = Vec::new();
                sol.basic_vars = Vec::new();
                sol
            }
        };
        if first {
            self.children += 1;
        }
        let mut out = out;
        out.dualized = true;
        out.reopt_form = Some(ReoptForm::Dual);
        Some(out)
    }

    /// The restricted steepest-edge frame's `Y` columns: the dual form's `y` (row) columns, by
    /// variable; the dual-row logicals are not.
    fn y_mask(&self) -> Vec<bool> {
        let nrows = self.form.lp.num_rows();
        let mut out: Vec<bool> = self
            .form
            .cols
            .iter()
            .map(|kind| {
                matches!(
                    kind,
                    DualCol::RowPlus(_) | DualCol::RowMinus(_) | DualCol::RowFree(_)
                )
            })
            .collect();
        out.extend(std::iter::repeat_n(false, nrows));
        out
    }

    /// The dual form's steepest-edge seed from the root's dual steepest-edge weights by variable:
    /// a nonbasic dual column's norm over the `y`-held basic positions is the primal pivot row of
    /// the row its primal counterpart is basic in, over the nonbasic slacks — the dual
    /// steepest-edge weight of that row (a slack's own unit entry included, as the `y` column's
    /// is) — so `γ_k = w[counterpart]`, and `1.0` where the root has no weight for it (a basic
    /// dual column, a dual-row logical, no weights given).
    fn seed_pse_weights(&self, root_edge_weight: &[f64]) -> Vec<f64> {
        let ncols = self.form.lp.num_cols();
        let ntot = ncols + self.form.lp.num_rows();
        let mut out = vec![1.0; ntot];
        if root_edge_weight.len() != self.n + self.m {
            return out;
        }
        for (k, kind) in self.form.cols.iter().enumerate() {
            let counterpart = match *kind {
                DualCol::BoundPlus(j) | DualCol::BoundMinus(j) | DualCol::ColFree(j) => j,
                DualCol::RowPlus(i) | DualCol::RowMinus(i) | DualCol::RowFree(i) => self.n + i,
            };
            let w = root_edge_weight[counterpart];
            if w > 0.0 {
                out[k] = w;
            }
        }
        out
    }

    fn fall_back(&mut self) -> Option<Solution> {
        self.fallbacks += 1;
        None
    }

    /// Write the node's bounds into the dual form's costs: the columns the previous child moved
    /// go back to the root's, then each `(j, lo, hi)` sets `−lo` on `z⁺_j` and `hi` on `z⁻_j` (a
    /// fixed column's `−lo` on `s_j`). `false` when a bound needs a column the form has not got.
    fn apply_bounds(&mut self, changes: &[(usize, f64, f64)]) -> bool {
        let dirty = std::mem::take(&mut self.dirty);
        for j in dirty {
            let (lo, hi) = (self.root_lo[j], self.root_hi[j]);
            self.write_bound_costs(j, lo, hi);
        }
        let mut ok = true;
        for &(j, lo, hi) in changes {
            if j >= self.n {
                ok = false;
                break;
            }
            // a finite bound needs its column; an infinite one needs the column absent.
            let lower_ok = if lo == hi {
                self.sfree[j].is_some() || (self.zp[j].is_some() && self.zm[j].is_some())
            } else {
                lo.is_finite() == self.zp[j].is_some() && self.sfree[j].is_none()
            };
            let upper_ok = if lo == hi {
                lower_ok
            } else {
                hi.is_finite() == self.zm[j].is_some()
            };
            if !(lower_ok && upper_ok) {
                ok = false;
                break;
            }
            self.write_bound_costs(j, lo, hi);
            self.dirty.push(j);
        }
        if !ok {
            // leave the form on the root's costs for the next node.
            let dirty = std::mem::take(&mut self.dirty);
            for j in dirty {
                let (lo, hi) = (self.root_lo[j], self.root_hi[j]);
                self.write_bound_costs(j, lo, hi);
            }
        }
        ok
    }

    fn write_bound_costs(&mut self, j: usize, lo: f64, hi: f64) {
        let obj = &mut self.form.lp.obj;
        if let Some(k) = self.sfree[j] {
            obj[k] = -lo;
        }
        if let Some(k) = self.zp[j] {
            obj[k] = if lo.is_finite() { -lo } else { 0.0 };
        }
        if let Some(k) = self.zm[j] {
            obj[k] = if hi.is_finite() { hi } else { 0.0 };
        }
    }

    /// The parent's primal statement carried onto the dual form (see the module doc). `None`
    /// when a nonbasic sits where the form has no column for it, or the seats do not count `n`.
    fn dual_statement(&self, primal: &[BasisStatus]) -> Option<Vec<BasisStatus>> {
        let ncols = self.form.lp.num_cols();
        let nrows = self.form.lp.num_rows(); // = self.n
        let mut out = Vec::with_capacity(ncols + nrows);
        for k in 0..ncols {
            out.push(if self.form.lp.col_lower[k].is_finite() {
                BasisStatus::NonbasicLower
            } else {
                BasisStatus::NonbasicFree
            });
        }
        // the dual rows' logicals: fixed at `c_j`, nonbasic at that value.
        out.resize(ncols + nrows, BasisStatus::NonbasicLower);
        let mut basics = 0usize;
        // indexes the four per-column maps beside `primal` by `j`.
        #[allow(clippy::needless_range_loop)]
        for j in 0..self.n {
            let seat = match primal[j] {
                BasisStatus::Basic => continue,
                BasisStatus::NonbasicLower => self.zp[j].or(self.sfree[j]),
                BasisStatus::NonbasicUpper => self.zm[j].or(self.sfree[j]),
                // a free nonbasic column has no `z`: its dual row's logical takes the seat.
                BasisStatus::NonbasicFree => Some(ncols + j),
            };
            let k = seat?;
            out[k] = BasisStatus::Basic;
            basics += 1;
        }
        for i in 0..self.m {
            let seat = match primal[self.n + i] {
                BasisStatus::Basic => continue,
                BasisStatus::NonbasicLower => self.yp[i].or(self.yfree[i]),
                BasisStatus::NonbasicUpper => self.ym[i].or(self.yfree[i]),
                BasisStatus::NonbasicFree => None,
            };
            let k = seat?;
            out[k] = BasisStatus::Basic;
            basics += 1;
        }
        (basics == nrows).then_some(out)
    }

    /// The dual form's final statement read back as the primal's: a basic `z⁺_j` is column `j`
    /// nonbasic at its lower bound, a basic `y⁺_i` is row `i` binding at its lower bound, and so
    /// on; a basic dual-row logical is column `j` nonbasic at whichever bound `x_j` sits on.
    /// `None` when the result does not count exactly `m` primal basics.
    fn primal_statement(
        &self,
        dual: &[BasisStatus],
        x: &[f64],
        lp: &Model,
        changes: &[(usize, f64, f64)],
        tol: f64,
    ) -> Option<(Vec<BasisStatus>, Vec<usize>)> {
        let ncols = self.form.lp.num_cols();
        if dual.len() != ncols + self.n || x.len() != self.n {
            return None;
        }
        let mut out = vec![BasisStatus::Basic; self.n + self.m];
        for (k, kind) in self.form.cols.iter().enumerate() {
            if dual[k] != BasisStatus::Basic {
                continue;
            }
            match *kind {
                DualCol::BoundPlus(j) | DualCol::ColFree(j) => out[j] = BasisStatus::NonbasicLower,
                DualCol::BoundMinus(j) => out[j] = BasisStatus::NonbasicUpper,
                DualCol::RowPlus(i) | DualCol::RowFree(i) => {
                    out[self.n + i] = BasisStatus::NonbasicLower;
                }
                DualCol::RowMinus(i) => out[self.n + i] = BasisStatus::NonbasicUpper,
            }
        }
        for j in 0..self.n {
            if dual[ncols + j] != BasisStatus::Basic {
                continue;
            }
            // the dual row's logical is basic: column `j` is nonbasic with a zero reduced cost;
            // its seat is the bound its value sits on under the node's bounds.
            let (mut lo, mut hi) = (lp.col_lower[j], lp.col_upper[j]);
            for &(c, l, h) in changes {
                if c == j {
                    lo = l;
                    hi = h;
                }
            }
            out[j] = if lo.is_finite() && (x[j] - lo).abs() <= tol {
                BasisStatus::NonbasicLower
            } else if hi.is_finite() && (x[j] - hi).abs() <= tol {
                BasisStatus::NonbasicUpper
            } else if lo.is_finite() {
                BasisStatus::NonbasicLower
            } else if hi.is_finite() {
                BasisStatus::NonbasicUpper
            } else {
                BasisStatus::NonbasicFree
            };
        }
        let basic_vars: Vec<usize> = (0..self.n + self.m)
            .filter(|&k| out[k] == BasisStatus::Basic)
            .collect();
        (basic_vars.len() == self.m).then_some((out, basic_vars))
    }
}

impl<'a> Solver<'a> {
    /// The primal driver's warm entry: seat `statement`, factorize it, and run the primal phases
    /// from it — phase 1 only if the seated point is not feasible, then phase 2. The mirror of
    /// `warm_run_persist` for a solve whose start is primal feasible and dual infeasible (the
    /// small-basis child: a cost change on the dual form). A statement the solver was persisted on
    /// skips the restore and the factorization; a restored statement that factorizes singular is
    /// not repaired — the solve is abandoned to the all-logical start and flagged on
    /// `Solution::warm_restart_abandoned`, which the caller reads as "not a basis to stand on".
    pub(super) fn warm_run_primal_persist(
        mut self,
        statement: &[BasisStatus],
    ) -> (Solution, Persist) {
        assert_eq!(
            statement.len(),
            self.core.ntot,
            "warm statement must cover every variable (n + m = {})",
            self.core.ntot
        );
        if self.core.m == 0 {
            let sol = self.solve_no_rows();
            return (sol, self.into_persist());
        }
        let same_basis = self.core.lu_valid
            && !self.core.singular_basis
            && statement.iter().zip(&self.core.status).all(|(w, s)| {
                matches!(
                    (w, s),
                    (BasisStatus::Basic, VarStatus::Basic)
                        | (
                            BasisStatus::NonbasicLower,
                            VarStatus::Nonbasic(NonbasicAt::Lower)
                        )
                        | (
                            BasisStatus::NonbasicUpper,
                            VarStatus::Nonbasic(NonbasicAt::Upper)
                        )
                        | (
                            BasisStatus::NonbasicFree,
                            VarStatus::Nonbasic(NonbasicAt::Zero)
                        )
                )
            });
        // the entry's own passes over the variables: the statement compared above, the restore
        // below when it differs, and the parking of the nonbasics.
        self.core
            .charge(self.core.ntot * if same_basis { 2 } else { 3 });
        if !same_basis {
            self.core.basis.clear();
            for (k, &st) in statement.iter().enumerate() {
                self.core.status[k] = match st {
                    BasisStatus::Basic => {
                        self.core.basis.push(k);
                        VarStatus::Basic
                    }
                    BasisStatus::NonbasicLower => VarStatus::Nonbasic(NonbasicAt::Lower),
                    BasisStatus::NonbasicUpper => VarStatus::Nonbasic(NonbasicAt::Upper),
                    BasisStatus::NonbasicFree => VarStatus::Nonbasic(NonbasicAt::Zero),
                };
            }
            assert_eq!(
                self.core.basis.len(),
                self.core.m,
                "a warm statement must have exactly m = {} basic variables",
                self.core.m
            );
            self.core.startup_no_repair = true;
            self.refactorize_basis();
            self.core.startup_no_repair = false;
            if self.core.singular_basis {
                self.core.singular_basis = false;
                self.core.warm_restart_abandoned = true;
                self.abandon_to_all_logical();
                debug_assert!(!self.core.singular_basis);
            }
            // inherited weights describe the statement the solver was persisted on; a restore is
            // another basis, and the frame starts over (the shipped child resets its steepest-edge
            // weights on a restore the same way).
            self.primal.pricer.reset(self.core.ntot);
        }
        // Park every nonbasic on its seated side at the model's bounds, then the basics from them.
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
            let (at, xk) = match at {
                NonbasicAt::Lower if lo.is_finite() => (NonbasicAt::Lower, lo),
                NonbasicAt::Upper if hi.is_finite() => (NonbasicAt::Upper, hi),
                _ if lo.is_finite() => (NonbasicAt::Lower, lo),
                _ if hi.is_finite() => (NonbasicAt::Upper, hi),
                _ => (NonbasicAt::Zero, 0.0),
            };
            self.core.status[k] = VarStatus::Nonbasic(at);
            self.core.x[k] = xk;
        }
        self.core.recompute_basic_values();
        if self.hit_resource_limit() {
            return self.finish_persist(Status::IterationLimit);
        }
        let snap = self.phase_snap();
        let early = self.phase1();
        self.core.phases.phase1 = self.phase_delta(snap);
        if let Some(status) = early {
            return self.finish_persist(status);
        }
        let snap = self.phase_snap();
        let status = self.phase2();
        self.core.phases.primal2 = self.phase_delta(snap);
        self.finish_persist(status)
    }
}

/// [`super::solve_dual_form_primal`]: the
/// from the `z` basis, on a dive of its own.
pub(super) fn solve_root(lp: &Model, opts: &Options) -> Option<Solution> {
    let mut dive = DualDive::new(lp);
    dive.solve_root(lp, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::simplex::{PresolveMode, solve};
    use crate::model::ModelBuilder;

    /// max 5x + 4y  s.t.  6x + 4y ≤ 24,  x + 2y ≤ 6,  0 ≤ x, y ≤ 10 — the branching model the
    /// handle gates use; its root is x = 3, y = 1.5.
    fn branching_lp() -> Model {
        let mut b = ModelBuilder::new().named("SMALL_BASIS_TINY");
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 5.0, 0.0, 10.0);
        let y = b.add_var("y", 4.0, 0.0, 10.0);
        b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
        b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
        b.build().expect("branching model is valid")
    }

    fn dual_opts() -> Options {
        Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..Options::default()
        }
    }

    // The carry is statement to statement: a primal statement mapped onto the dual form and
    // back is itself, with exactly `n` dual basics in between.
    #[test]
    fn the_basis_map_round_trips_the_roots_statement() {
        let lp = branching_lp();
        let root = solve(&lp, &dual_opts());
        assert_eq!(root.status, Status::Optimal);
        let dive = DualDive::new(&lp);
        let dual = dive
            .dual_statement(&root.var_status)
            .expect("the root's statement seats on the dual form");
        assert_eq!(
            dual.iter().filter(|&&s| s == BasisStatus::Basic).count(),
            lp.num_cols()
        );
        let (back, basic_vars) = dive
            .primal_statement(&dual, &root.x, &lp, &[], 1e-9)
            .expect("the dual statement reads back as a primal one");
        assert_eq!(back, root.var_status);
        // row assignment is free on a restore: the same basic set, whatever order the rows took.
        let (mut ours, mut theirs) = (basic_vars, root.basic_vars.clone());
        ours.sort_unstable();
        theirs.sort_unstable();
        assert_eq!(ours, theirs);
    }

    /// A child's bound change lands on the dual form as a cost, and only there; a bound the
    /// form has no column for is refused, and the form is left on the root's costs.
    #[test]
    fn a_bound_change_is_a_cost_change_and_an_unpriced_bound_is_refused() {
        let lp = branching_lp();
        let mut dive = DualDive::new(&lp);
        let root_obj = dive.form.lp.obj.clone();
        assert!(dive.apply_bounds(&[(0, 3.0, 10.0)]));
        let k = dive.zp[0].expect("x has a lower bound column");
        assert_eq!(dive.form.lp.obj[k], -3.0);
        // the next node resets it before applying its own.
        assert!(dive.apply_bounds(&[(1, 0.0, 1.0)]));
        assert_eq!(dive.form.lp.obj[k], -0.0);
        assert_eq!(dive.form.lp.obj[dive.zm[1].unwrap()], 1.0);
        // a bound that turns infinite has a column the form must keep priced: refused.
        assert!(!dive.apply_bounds(&[(0, f64::NEG_INFINITY, 10.0)]));
        assert_eq!(dive.form.lp.obj, root_obj);
    }

    /// The mirror's frame is the shipped child's, weight for weight: after a child on the dual
    /// form priced on the restricted steepest-edge frame, every nonbasic dual column's weight is
    /// the dual steepest-edge weight of the row its primal counterpart is basic in at the child's
    /// optimum — the exact norm a cold dual simplex on the same bounds maintains from its slack
    /// basis. Two children, both with a unique nondegenerate optimum so the two sides meet at the
    /// same basis: `x ≤ 2` (`y` and one slack basic — a real norm), then `x ≤ 2, y ≤ 1` (the slack
    /// basis — unit weights).
    #[test]
    fn the_restricted_frame_is_the_primal_dual_steepest_edge_weight_exactly() {
        let lp = branching_lp();
        let opts = Options {
            scale: false,
            reopt_dual_form: ReoptDualForm::On,
            reopt_dual_steepest_edge: true,
            ..dual_opts()
        };
        let root = solve(&lp, &opts);
        assert_eq!(root.status, Status::Optimal);
        let ntot = lp.num_cols() + lp.num_rows();
        // `LpReopt::set_root_edge_weights`: the root's weights by variable.
        let mut root_edge_weight = vec![0.0; ntot];
        for (&w, &v) in root
            .dse_weights
            .as_deref()
            .expect("the dual carry reports its weights")
            .iter()
            .zip(&root.basic_vars)
        {
            root_edge_weight[v] = w;
        }
        let mut dive = DualDive::new(&lp);
        let mut parent = root.var_status.clone();
        let nodes: [&[(usize, f64, f64)]; 2] = [&[(0, 0.0, 2.0)], &[(0, 0.0, 2.0), (1, 0.0, 1.0)]];
        for (k, bounds) in nodes.iter().enumerate() {
            let warm = WarmStart {
                basis: &parent,
                bound_changes: bounds,
            };
            let child = dive
                .reoptimize(&lp, &warm, &opts, &root_edge_weight, None)
                .expect("the dual form carries the child");
            assert_eq!(child.status, Status::Optimal, "child {k}");
            parent = child.var_status.clone();
            // the shipped side of the mirror: the cold dual simplex on the same bounds.
            let mut bounded = lp.clone();
            for &(j, lo, hi) in bounds.iter() {
                bounded.col_lower[j] = lo;
                bounded.col_upper[j] = hi;
            }
            let cold = solve(
                &bounded,
                &Options {
                    scale: false,
                    ..dual_opts()
                },
            );
            assert_eq!(cold.status, Status::Optimal, "child {k}");
            assert!(
                (cold.objective - child.objective).abs() <= 1e-9 * (1.0 + cold.objective.abs()),
                "child {k}: same optimum"
            );
            let persist = dive
                .persist
                .as_ref()
                .expect("the child persisted its parts");
            let weights = &persist.parts.primal_pse_weight;
            let status = &persist.parts.status;
            let cold_weights = cold.dse_weights.as_deref().expect("dual carry weights");
            let mut checked = 0;
            for (r, &v) in cold.basic_vars.iter().enumerate() {
                let w = cold_weights[r];
                let columns: [Option<usize>; 3] = if v < dive.n {
                    [dive.zp[v], dive.zm[v], dive.sfree[v]]
                } else {
                    let i = v - dive.n;
                    [dive.yp[i], dive.ym[i], dive.yfree[i]]
                };
                for col in columns.into_iter().flatten() {
                    assert!(
                        !matches!(status[col], VarStatus::Basic),
                        "child {k}: the counterpart of a primal basic is nonbasic on the dual form"
                    );
                    assert!(
                        (weights[col] - w).abs() <= 1e-9 * w.max(1.0),
                        "child {k}, dual column {col} of primal variable {v}: mirror weight {} vs \
                         dual steepest-edge weight {w}",
                        weights[col]
                    );
                    checked += 1;
                }
            }
            assert!(
                checked >= lp.num_rows(),
                "child {k}: every primal basic was checked"
            );
        }
    }

    /// The race re-enters a child on the basis its round left it at: a child stopped at one
    /// pivot resumes from there — nothing restored, no child counted twice — and concludes at the
    /// same optimum the uninterrupted child reaches.
    #[test]
    fn a_child_stopped_at_its_iteration_limit_resumes_where_it_stood() {
        let lp = branching_lp();
        let opts = Options {
            scale: false,
            reopt_dual_form: ReoptDualForm::On,
            ..dual_opts()
        };
        let root = solve(&lp, &opts);
        assert_eq!(root.status, Status::Optimal);
        // both columns move, so the child cannot conclude in one pivot.
        let bounds: &[(usize, f64, f64)] = &[(0, 0.0, 2.0), (1, 0.0, 1.0)];
        let warm = WarmStart {
            basis: &root.var_status,
            bound_changes: bounds,
        };
        let mut whole = DualDive::new(&lp);
        let reference = whole
            .reoptimize(&lp, &warm, &opts, &[], None)
            .expect("the dual form carries the child");
        assert_eq!(reference.status, Status::Optimal);
        assert!(
            reference.iters >= 2,
            "the child needs at least two pivots to be interruptible"
        );

        let mut dive = DualDive::new(&lp);
        let stopped = dive
            .reoptimize(
                &lp,
                &warm,
                &Options {
                    max_iters: 1,
                    ..opts.clone()
                },
                &[],
                None,
            )
            .expect("the dual form carries the child");
        assert_eq!(stopped.status, Status::IterationLimit);
        assert_eq!(stopped.iters, 1);
        assert_eq!(dive.children, 1);
        let resumed = dive
            .resume(&lp, &warm, &opts, None)
            .expect("the stopped child resumes");
        assert_eq!(resumed.status, Status::Optimal);
        assert_eq!(dive.children, 1, "a resumed entry is not another child");
        assert!(
            (resumed.objective - reference.objective).abs()
                <= 1e-9 * (1.0 + reference.objective.abs()),
            "resumed {} vs whole {}",
            resumed.objective,
            reference.objective
        );
        assert_eq!(resumed.reopt_form, Some(ReoptForm::Dual));
        assert!(
            !resumed.warm_restart_abandoned,
            "the resume stands on the persisted basis, nothing is restored"
        );
    }

    /// The race's round on the dual form stops on work: a child capped below the work it needs
    /// stops at its iteration limit past the cap and short of the whole child's work, and the
    /// resume concludes at the uninterrupted child's optimum.
    #[test]
    fn a_child_stopped_at_its_work_cap_resumes_where_it_stood() {
        let lp = branching_lp();
        let opts = Options {
            scale: false,
            reopt_dual_form: ReoptDualForm::On,
            ..dual_opts()
        };
        let root = solve(&lp, &opts);
        assert_eq!(root.status, Status::Optimal);
        let bounds: &[(usize, f64, f64)] = &[(0, 0.0, 2.0), (1, 0.0, 1.0)];
        let warm = WarmStart {
            basis: &root.var_status,
            bound_changes: bounds,
        };
        let mut whole = DualDive::new(&lp);
        let reference = whole
            .reoptimize(&lp, &warm, &opts, &[], None)
            .expect("the dual form carries the child");
        assert_eq!(reference.status, Status::Optimal);
        assert!(reference.iters >= 2, "the child must be interruptible");
        assert!(reference.work > 0, "the child's work is counted");

        let mut dive = DualDive::new(&lp);
        let cap = 1;
        let stopped = dive
            .reoptimize(&lp, &warm, &opts, &[], Some(cap))
            .expect("the dual form carries the child");
        assert_eq!(stopped.status, Status::IterationLimit);
        assert!(stopped.work >= cap, "it stopped past its cap");
        assert!(
            stopped.iters < reference.iters && stopped.work < reference.work,
            "a capped child stops short of the whole: {} pivots and {} work against {} and {}",
            stopped.iters,
            stopped.work,
            reference.iters,
            reference.work
        );
        let resumed = dive
            .resume(&lp, &warm, &opts, None)
            .expect("the stopped child resumes");
        assert_eq!(resumed.status, Status::Optimal);
        assert!(
            (resumed.objective - reference.objective).abs()
                <= 1e-9 * (1.0 + reference.objective.abs()),
            "resumed {} vs whole {}",
            resumed.objective,
            reference.objective
        );
    }
}
