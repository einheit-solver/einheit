//! The **driver spine** carved out of the `Solver` loop (issue #563): the top-level `run`
//! dispatch, the pivot/factorization plumbing both simplex drivers share (FTRAN/BTRAN
//! wrappers, `apply_step`, the residual-triggered refactorize, the pivot-row projection), the
//! basis-state maintenance (`refactorize_basis`, `rehash_basis`, `repair_singular_basis`,
//! `recompute_basic_values`), and result packaging (`finish`, Farkas-ray extraction). These
//! are additional `impl Solver` methods, moved verbatim; the primal/dual drivers in the
//! sibling modules call the shared plumbing through `pub(super)`. See [[simplex-driver]],
//! [[basis-factorization]], [[lp-numerics]].

use super::*;

impl<
    'a,
    B: Basis,
    P: Pricing,
    R: RatioTest,
    O: SolveOrchestrator,
    DP: DualPricer,
    DR: DualRatioTest,
    H: DualPhase1,
> Solver<'a, B, P, R, O, DP, DR, H>
{
    /// Drive the solve and package the result in the model's original sense.
    pub(super) fn run(mut self) -> Solution {
        // Trivial model (no rows): the optimum is each variable pushed to its best finite bound.
        if self.m == 0 {
            return self.solve_no_rows();
        }

        // Factorize the all-logical starting basis (`B = −I`) before the first solve. The
        // all-logical `B = −I` is never singular, so `singular_basis` can only be set here by a
        // code bug (e.g. a column that lacks its own slack entry). Treat that as a hard failure.
        self.refactorize_basis();
        assert!(
            !self.singular_basis,
            "startup refactorize on the all-logical basis (B = −I) returned singular — \
             this is a code bug: the logical basis is always nonsingular"
        );

        // Park every nonbasic structural/logical variable at a finite bound (or 0 if free), then
        // set the basic logicals to satisfy `A x − I s = 0`.
        self.init_nonbasic_at_bounds();
        self.recompute_basic_values();

        // Dual driver (#131): keep the basis dual-feasible and drive out primal infeasibility. The
        // cold all-logical basis is generally **not** dual-feasible, so dual **phase 1** (#141) first
        // makes it dual-feasible by cost-shifting (`dual-phase-1`); then the phase-2 spine (#137)
        // drives out primal infeasibility. After phase 2 reaches the *shifted* optimum (a
        // primal-feasible basis) the shift is removed and a short primal phase 2 re-optimizes under the
        // true costs — the clean handoff. (Warm starts skip phase 1; the parent basis is already
        // dual-feasible — the B&B hot path, a later sub-issue.)
        if self.opts.driver == Driver::Dual {
            // Bound-flip phase 1 (#267): the dual reaches dual feasibility on a synthetic-bound
            // subproblem with its own pivots — no cost shift, so no post-handoff primal cleanup. It
            // runs the phase-2 spine internally (on the synthetic problem) before restoring the true
            // bounds and returns the *true-problem* status directly.
            // #819 Phase 3: the phase-1 identity is the monomorphized `H::USES_BOUND_FLIP` const, not
            // the runtime `dual_phase1` enum — same value, byte-identical decision. Kept a COLD branch
            // (once per solve, plan §3.2): `H` names the strategy but does not stamp out extra copies
            // of the phase-2 hot loop.
            if H::USES_BOUND_FLIP {
                let snap = self.phase_snap();
                let status = self.dual_phase1_bound_flip();
                self.phases.phase1 = self.phase_delta(snap);
                // #16/#721 robustness fallback: bound-flip phase 1 either could not establish a
                // dual-feasible handoff (the #16 degenerate small/boxed synthetic-stall pathology) or
                // its post-handoff true-bounds loop degenerate-ground past the #721 early-abandon
                // budget (assignment / QAP roots) — both never on the broad-9, see
                // `dual_phase1_bound_flip`. Re-run this solve via the robust cost-shifting phase 1
                // instead of surfacing a false IterationLimit. Reset the cold all-logical basis
                // (refactorize + re-seat) so the cost-shift path starts clean, then fall through to it.
                if self.bound_flip_phase1_fell_back {
                    // The abandoned bound-flip attempt was a strategy choice, not progress toward the
                    // answer — the cost-shift retry is a *fresh* solve of the same LP. Reset the
                    // iteration count so the resource cap (and the Bland trigger) measure the chosen
                    // strategy's work, not the discarded attempt's (#721): without this the cost-shift
                    // path would inherit the budget the bound-flip grind already spent and could hit a
                    // false cap immediately. `cost` is untouched by bound-flip (it only flips bounds,
                    // restored above), so there is no shift/perturbation to strip here.
                    self.iters = 0;
                    // #731: the #721 fallback reset is an *uncategorized* refactorize (neither
                    // residual / eta-budget / singular-repair) — count it so the choke-point total
                    // partitions exactly.
                    self.other_refactorizes += 1;
                    self.refactorize_basis();
                    assert!(
                        !self.singular_basis,
                        "cost-shift fallback: the all-logical basis (B = -I) is never singular"
                    );
                    self.init_nonbasic_at_bounds();
                    self.recompute_basic_values();
                    // fall through to the cost-shifting phase-1 path below.
                } else {
                    // `phase1_bound_flip` may conclude on the synthetic subproblem (unbounded ⇒ a free
                    // var stays dual-infeasible at true costs ⇒ primal unbounded; iteration limit; or a
                    // singular mid-solve). A conclusive status stands; on a dual-feasible handoff it runs
                    // the true-bounds phase-2 spine itself and returns its status.
                    return self.finish(status);
                }
            }
            let snap = self.phase_snap();
            let shift = self.dual_phase1();
            self.phases.phase1 = self.phase_delta(snap);
            // #223: perturb the (shifted) costs toward dual feasibility to break degeneracy — only when
            // the basis is not near-optimal. The maintained reduced costs (if any) are recomputed at the
            // phase-2 loop top, so the perturbed costs are picked up there.
            let perturbed = self.dual_apply_perturbation();
            if perturbed {
                self.dual_d_valid = false;
            }
            let snap = self.phase_snap();
            let status = self.dual_phase2();
            self.phases.dual_loop = self.phase_delta(snap);
            // A conclusive non-optimal status (infeasible / iteration limit) stands — but the
            // perturbation MUST be stripped first (declaring on a perturbed basis is a false status,
            // #241/#267 strip-before-declare). The shift strip is harmless on a non-Optimal exit; the
            // perturbation strip is mandatory.
            if status != Status::Optimal {
                self.dual_strip_perturbation();
                return self.finish(status);
            }
            // Remove the phase-1 cost shift **and** the #223 perturbation, then re-optimize at the true
            // costs from the now primal-feasible basis. With neither shift nor perturbation this is a
            // no-op handoff; otherwise the primal finishes in a few cleanup pivots (the basis is already
            // primal-feasible — for perturbation the cleanup removes the small directed dual
            // infeasibilities the strip exposes, mirroring HiGHS `cleanup()`).
            let had_shift = shift.iter().any(|&s| s != 0.0);
            if had_shift {
                for (c, s) in self.cost.iter_mut().zip(&shift) {
                    *c -= s;
                }
            }
            self.dual_strip_perturbation();
            if had_shift || perturbed {
                let snap = self.phase_snap();
                let status = self.phase2();
                self.phases.primal2 = self.phase_delta(snap);
                return self.finish(status);
            }
            return self.finish(status);
        }

        // Phase 1: minimize the sum of bound infeasibilities until primal feasible.
        let snap = self.phase_snap();
        let early = self.phase1();
        self.phases.phase1 = self.phase_delta(snap);
        if let Some(status) = early {
            return self.finish(status);
        }
        // Phase 2: optimize the true objective from a feasible basis.
        let snap = self.phase_snap();
        let status = self.phase2();
        self.phases.primal2 = self.phase_delta(snap);
        self.finish(status)
    }

    /// No-constraint model: optimize each variable independently within its box.
    pub(super) fn solve_no_rows(&self) -> Solution {
        use crate::solution::BasisStatus;
        let mut x = vec![0.0; self.n];
        // #925: with `m == 0` there is no basis — every variable is nonbasic at the bound the
        // objective pushes it to (`ntot = n`, zero `Basic` entries).
        let mut var_status = vec![BasisStatus::NonbasicFree; self.n];
        for j in 0..self.n {
            let c = self.cost[j];
            // Internal sense is minimization.
            if c > 0.0 {
                if self.lo[j].is_infinite() {
                    return self.unbounded(x);
                }
                x[j] = self.lo[j];
                var_status[j] = BasisStatus::NonbasicLower;
            } else if c < 0.0 {
                if self.hi[j].is_infinite() {
                    return self.unbounded(x);
                }
                x[j] = self.hi[j];
                var_status[j] = BasisStatus::NonbasicUpper;
            } else {
                // Zero cost: any feasible value; prefer a finite bound, else 0 (`Free`).
                x[j] = if self.lo[j].is_finite() {
                    var_status[j] = BasisStatus::NonbasicLower;
                    self.lo[j]
                } else if self.hi[j].is_finite() {
                    var_status[j] = BasisStatus::NonbasicUpper;
                    self.hi[j]
                } else {
                    0.0
                };
            }
        }
        let objective = self.report_objective(&x);
        Solution {
            status: Status::Optimal,
            objective,
            x,
            iters: 0,
            residual_refactorizes: 0,
            eta_budget_refactorizes: 0,
            refactorizes: 0,
            lu_fill_peak: 0,
            lu_fill_sum: 0,
            xb_resyncs: 0,
            singular_repairs: 0,
            other_refactorizes: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            dse_batched_recomputes: 0,
            dse_refactor_sweeps: 0,
            positive_edge_overrides: 0,
            #[cfg(feature = "stats")]
            validation_btran_count: 0,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: 0,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: 0,
            dual_cycle_breaks: 0,
            bound_flips: 0,
            bound_flip_steps: 0,
            bound_flip_phase1_fell_back: false,
            bound_flip_handoff_iters: 0,
            farkas_ray: None,
            phases: PhaseBreakdown::default(),
            // No-rows shortcut never builds a basis or runs DSE (#196 HOOK 2).
            dse_weights: None,
            basic_vars: Vec::new(),
            var_status,
        }
    }

    fn unbounded(&self, x: Vec<f64>) -> Solution {
        Solution {
            status: Status::Unbounded,
            objective: f64::NAN,
            x,
            iters: self.iters,
            residual_refactorizes: self.residual_refactorizes,
            eta_budget_refactorizes: self.eta_budget_refactorizes,
            refactorizes: self.refactorizes,
            lu_fill_peak: self.lu_fill_peak,
            lu_fill_sum: self.lu_fill_sum,
            xb_resyncs: self.xb_resyncs,
            singular_repairs: self.singular_repairs,
            other_refactorizes: self.other_refactorizes,
            dse_rechooses: self.dse_rechooses,
            dse_recomputes: self.dse_recomputes,
            dse_batched_recomputes: self.dse_batched_recomputes,
            dse_refactor_sweeps: self.dse_refactor_sweeps,
            positive_edge_overrides: self.positive_edge_overrides,
            #[cfg(feature = "stats")]
            validation_btran_count: self.validation_btran_count,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: self.validation_btran_support_sum,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: self.validation_btran_sparse_routable,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: self.chuzr_sweep_calls,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: self.chuzr_sweep_nanos,
            dual_cycle_breaks: self.dual_cycle_breaks,
            bound_flips: self.bound_flips,
            bound_flip_steps: self.bound_flip_steps,
            bound_flip_phase1_fell_back: self.bound_flip_phase1_fell_back,
            bound_flip_handoff_iters: self.bound_flip_handoff_iters,
            farkas_ray: None,
            phases: self.phases,
            // #196 HOOK 2: this early-unbounded path never runs DSE; expose the basis it had.
            dse_weights: None,
            basic_vars: self.basis.clone(),
            // #925: unbounded was detected mid-scan of the no-rows shortcut — no meaningful
            // per-variable statement exists (statuses were never assigned). Empty, like a
            // presolve-proven conclusion.
            var_status: Vec::new(),
        }
    }

    /// Place each nonbasic variable at a finite bound, preferring the lower bound; a free variable
    /// (both bounds infinite) is parked at 0.
    fn init_nonbasic_at_bounds(&mut self) {
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let at = if self.lo[k].is_finite() {
                    NonbasicAt::Lower
                } else if self.hi[k].is_finite() {
                    NonbasicAt::Upper
                } else {
                    NonbasicAt::Zero
                };
                self.status[k] = VarStatus::Nonbasic(at);
                self.x[k] = self.nonbasic_value(k, at);
            }
        }
    }

    pub(super) fn nonbasic_value(&self, k: usize, at: NonbasicAt) -> f64 {
        match at {
            NonbasicAt::Lower => self.lo[k],
            NonbasicAt::Upper => self.hi[k],
            NonbasicAt::Zero => 0.0,
        }
    }

    /// Recompute the basic variables' values so that `A x − I s = 0` given the nonbasic values.
    /// `x_B = B⁻¹ (−N x_N)` (an FTRAN), where `N x_N` is the contribution of the nonbasic columns
    /// to each row.
    pub(super) fn recompute_basic_values(&mut self) {
        // rhs_i = − Σ_{k nonbasic} a_{i,k} x_k   (the augmented system's RHS is 0)
        self.rhs_buf.iter_mut().for_each(|r| *r = 0.0);
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let xk = self.x[k];
                if xk != 0.0 {
                    for &(row, val) in &self.cols[k] {
                        self.rhs_buf[row] -= val * xk;
                    }
                }
            }
        }
        self.orchestrator
            .ftran(&self.basis_fact, &self.rhs_buf, &mut self.out_buf);
        for i in 0..self.m {
            self.x[self.basis[i]] = self.out_buf[i];
        }
    }

    /// Rebuild the basis factorization from the current `basis[i]` columns of `[A | −I]`. Used at
    /// startup and whenever the factorization asks to refactorize (eta budget / accuracy) or an
    /// update reports a singular pivot.
    pub(super) fn refactorize_basis(&mut self) {
        let view = BasisView {
            cols: &self.cols,
            basis: &self.basis,
        };
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        let fac_t0 = std::time::Instant::now();
        let ok = self.basis_fact.refactorize(&view);
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        {
            // LANE-2 (#15/#581): direct per-rebuild wall of the from-scratch LU factorize. samply
            // under-attributes it (scatter across build kernels); this is the only honest per-rebuild
            // sizing. Records every trigger (startup, residual, eta-budget, singular) — the true total.
            let dt = fac_t0.elapsed().as_nanos() as u64;
            self.factorize_nanos += dt;
            self.factorize_samples.push(dt);
        }
        if !ok {
            // Mid-solve singular basis (#210): a rank-deficient basis the LU cannot factor. The
            // **#322 exact-retry** lives *inside* `refactorize` (a capped-Markowitz false singular
            // already retried with exact search), so reaching here means the basis is singular under
            // **exact** factorization too. **#322 basis repair**: rather than abort, complete the rank
            // by substituting the logical `−eᵣ` for each dependent basic column and re-factorize. If
            // the repair succeeds the solve continues from a full-rank basis (a different, valid
            // vertex); only a genuinely unrepairable singular sets `singular_basis` and stops the
            // loops (they check it at their top and exit with `IterationLimit`).
            if !self.repair_singular_basis() {
                self.singular_basis = true;
                return;
            }
            // Repaired: the nonbasic structurals we evicted moved to their bounds, so the basic
            // values are stale — restore `A x − I s = 0` against the new (full-rank) factors before
            // the common post-refactorize bookkeeping below.
            self.singular_repairs += 1;
            self.recompute_basic_values();
        }
        // Single choke point for every from-scratch factorization (startup, residual-drift, and
        // eta-budget / singular-update), so this is the true total regardless of trigger.
        self.refactorizes += 1;
        // LU-fill characterization (#495): sample the fresh base-factor nnz here — the one place
        // every from-scratch factor passes — and track its peak + running total. Read-only; the
        // shipped path is byte-for-byte unchanged.
        let fill = self.basis_fact.base_lu_nnz() as u64;
        self.lu_fill_peak = self.lu_fill_peak.max(fill);
        self.lu_fill_sum += fill;
        // A fresh factor is the natural point to discard accumulated ratio-test tolerance drift: any
        // EXPAND working tolerance built up against the old factor no longer applies (no-op otherwise).
        self.ratio.reset();
        // DSE weights. A refactorize rebuilds the factorization of the *same* basis `B`, so the absolute
        // norms `wᵢ = ‖B⁻ᵀeᵢ‖²` are mathematically unchanged. By default (lazy write-back only) the
        // weights are left untouched — the per-iteration CHUZR write-back-on-select is the whole drift
        // control. But under the **#22 smart guard** ([`DseConfig::smart_refresh`]) this is layer 3
        // of HiGHS's weight-accuracy schedule: a from-scratch factor is the cheapest point to refresh the
        // *whole* vector to exact (the fresh factors make each `eᵢ`-BTRAN accurate, and the rebuild
        // already paid the from-scratch cost), discarding the Forrest–Goldfarb round-off the recurrence
        // has accumulated. The per-pivot divergence/periodic layers (1,2) live in the dual loop; this is
        // the refactorize layer. `last_dse_recompute_iter` is reset so the periodic floor counts from here.
        // #844 sustain: no exact recompute at refactorize — the sustained recurrence (with the
        // sweep never skipped, see the dual loop) is trusted across rebuilds; the divergence
        // trigger in the dual loop remains the only reset. `dse-sustain-844`.
        if self.opts.dual.dse.smart_refresh
            && !self.dse_sustain_active
            && !self.dse_weight.is_empty()
        {
            #[cfg(feature = "ftran-profile")]
            let rc_t0 = std::time::Instant::now();
            let batched = self.recompute_dse_weights();
            #[cfg(feature = "ftran-profile")]
            {
                let dt = rc_t0.elapsed().as_nanos() as u64;
                self.dse_recompute_nanos += dt;
                self.dse_recompute_samples.push(dt);
            }
            self.dse_recomputes += 1;
            self.dse_batched_recomputes += u64::from(batched);
            self.last_dse_recompute_iter = self.iters;
        }
        // #14 safeguard: the basic values / reduced costs are now exact (no eta-chain drift), so the
        // dual no-entering branch may assess infeasibility against them. Cleared again by the first
        // pivot (`dual_phase2`). Any stale taboos belong to a different (now-replaced) factorization.
        self.dual_fresh_factors = true;
        self.dual_taboo_rows.iter_mut().for_each(|t| *t = false);
        // #343 visited-basis taboo: the eta chain that produced the visited bases is gone, so the
        // visited set is wiped (HiGHS `clearBadBasisChange` on refactorize), bounding its size. A plain
        // refactorize keeps the same basis *set* (only the factor is rebuilt), but a #322 singular
        // repair above *does* substitute logicals — either way `rehash_basis` re-derives the hash from
        // the (possibly repaired) `self.basis`, keeping it trivially in lock-step and absorbing both the
        // repair and the cycle-break's own forced refactorize. The cycle-taboo mask (`dual_cycle_taboo`)
        // is **not** touched here: the cycle break sets it *after* this call so it survives the forced
        // refactorize and masks the next CHUZR.
        if !self.dual_visited_bases.is_empty() {
            self.dual_visited_bases.clear();
        }
        self.rehash_basis();
        // #50: maintained reduced costs were accumulated through the now-discarded eta chain;
        // recompute them fresh against the new factors (done lazily at the dual loop's top, so
        // primal-driver refactorizes pay nothing here).
        self.dual_d_valid = false;
        // #513 positive-edge jump-detection: B⁻¹ changed wholesale, so the compatibility partition (a
        // B⁻¹·aggregate FTRAN) is stale — force a rebuild on the next dual-loop iteration (which first
        // recomputes the reduced costs the rebuild's degenerate set needs). `iters` ≤ next ⇒ "rebuild
        // now"; no-op off the armed dual path.
        self.positive_edge_next_refresh = self.iters;
    }

    /// **#343.** Recompute [`dual_basis_hash`](Self::dual_basis_hash) from scratch as the XOR of every
    /// basic column's [`column_hash`]. The incremental per-pivot `^=` keeps the hash current cheaply;
    /// this O(m) rebuild re-establishes the `hash == XOR over basis` invariant at the points where the
    /// basis is (re)established wholesale — dual-loop entry and every from-scratch refactorize — so the
    /// incremental path can never drift the hash away from `self.basis`. Cheap and dual-only (off the
    /// dual path `dual_cycle_taboo` is empty and the visited set is never consulted, so the hash is dead
    /// state, but the rebuild is a handful of XORs and not worth gating).
    pub(super) fn rehash_basis(&mut self) {
        let mut h = 0u64;
        for &b in &self.basis {
            h ^= column_hash(b);
        }
        self.dual_basis_hash = h;
    }

    /// **#322 basis repair — rank-completion with logicals.** Called when a from-scratch refactorize
    /// reports the current basis singular (under *exact* factorization, the genuine case). Restore
    /// full rank by replacing each dependent basic column with the logical (slack) `−eᵣ` of its row,
    /// then re-factorize. Returns `true` iff the repaired basis factors — leaving `self.basis_fact`
    /// holding that factorization, the evicted structurals parked at a bound, and the substituted
    /// logicals marked basic (the caller restores `x_B` and runs the post-refactorize bookkeeping).
    ///
    /// The dependent set comes from [`Basis::dependent_rows`], which runs the deterministic **exact**
    /// elimination and rank-completes *in one pass* — so this is a true rank-`k` completion, not the
    /// one-row-at-a-time cascade the capped re-factorize produced (`2026-06-12-basis-repair-322`
    /// "Mechanism A"). Each logical `−eᵣ` is a unit column with its only nonzero in the very row the
    /// elimination could not pivot, so substituting it is guaranteed to supply the missing pivot —
    /// provided that logical is not *already* basic (then its slack cannot be re-added and the
    /// deficiency is not this-logical-repairable: we decline and let the caller stop safely). The
    /// confirming refactorize is the proof the completion worked; if it still reports singular (a
    /// deficiency no single round of own-row logicals covers) we decline rather than loop.
    fn repair_singular_basis(&mut self) -> bool {
        let view = BasisView {
            cols: &self.cols,
            basis: &self.basis,
        };
        let pivots = self.basis_fact.dependent_pivots(&view);
        if pivots.is_empty() {
            // No dependent set (a factorization with no singularity analysis, or a false singular the
            // exact pass actually factors) — nothing to substitute. Decline; the caller stops safely.
            return false;
        }
        for &(position, row) in &pivots {
            let logical = self.n + row; // the slack `−e_row` that pivots the missing row
            // The repair logical must be free to enter: if it is already basic (it already spans), the
            // deficiency is not repairable by adding it. Decline and let the caller stop safely.
            if matches!(self.status[logical], VarStatus::Basic) {
                return false;
            }
            // Evict the redundant structural at this basis position to a finite bound (free → 0),
            // exactly as a nonbasic is parked at the cold start, and install the logical in its place.
            let evicted = self.basis[position];
            let at = if self.lo[evicted].is_finite() {
                NonbasicAt::Lower
            } else if self.hi[evicted].is_finite() {
                NonbasicAt::Upper
            } else {
                NonbasicAt::Zero
            };
            self.status[evicted] = VarStatus::Nonbasic(at);
            self.x[evicted] = self.nonbasic_value(evicted, at);
            self.basis[position] = logical;
            self.status[logical] = VarStatus::Basic;
        }
        // Re-factorize the completed basis. `refactorize` runs the configured Markowitz search (cap8
        // retries exact on a singular), so a clean factor here confirms the rank completion.
        let view = BasisView {
            cols: &self.cols,
            basis: &self.basis,
        };
        if !self.basis_fact.refactorize(&view) {
            return false;
        }
        // The basis changed (not merely re-factored), so the row edge-norms `wᵢ = ‖B⁻ᵀeᵢ‖²` no longer
        // describe it. Reset DSE weights to unit (the exact norm of the substituted logical rows, and
        // a safe restart elsewhere); the lazy CHUZR write-back re-tightens them as the dual proceeds.
        if !self.dse_weight.is_empty() {
            self.dse_weight.iter_mut().for_each(|w| *w = 1.0);
        }
        true
    }

    /// Feed the pricing rule the pivot it just took. For a basis change (`leaving` is `Some((row,
    /// var))`), a Devex-style rule also needs the **pivot row** `ρ = e_rᵀ B⁻¹` (`α_j = ρᵀ a_j`),
    /// which costs one extra BTRAN — computed only when the rule asks ([`Pricing::needs_pivot_row`]).
    /// On a bound flip (`leaving` is `None`) there is no basis change and nothing to update.
    pub(super) fn notify_pricer(
        &mut self,
        entering: usize,
        leaving: Option<(usize, usize)>,
        col: &[f64],
    ) {
        let Some((row, leaving_var)) = leaving else {
            return;
        };
        let pivot = col[row];
        if self.pricer.needs_pivot_row() {
            // Compute the pivot row into the reusable `alpha_buf`; take it out so the `&mut self`
            // `on_pivot` call doesn't alias it, then restore (a Vec move each way, zero-copy).
            let mut alpha = std::mem::take(&mut self.alpha_buf);
            self.compute_pivot_row(row, &mut alpha);
            let info = PivotInfo {
                entering,
                leaving: Some(leaving_var),
                pivot,
                pivot_row: &alpha,
            };
            self.pricer.on_pivot(&info);
            self.alpha_buf = alpha;
        } else {
            let info = PivotInfo {
                entering,
                leaving: Some(leaving_var),
                pivot,
                pivot_row: &[],
            };
            self.pricer.on_pivot(&info);
        }
    }

    /// Compute the Devex pivot row `α_j = ρᵀ a_j` (with `ρ = e_rᵀ B⁻¹`) into `alpha` (length `ntot`).
    ///
    /// The BTRAN of the unit RHS `e_row` is a **trivially sparse** solve, so it goes through the
    /// hyper-sparse [`btran_sparse`](Basis::btran_sparse): on the large LPs `ρ` comes back 98–99 %
    /// zeros (`80bau3b`/`greenbea`), and the entry's own density switch falls back to a dense sweep
    /// when `ρ` is dense (`25fv47`).
    ///
    /// **Phase 2 (this path, hyper-sparsity · milestone-4-scope):** with the [`RowView`] the
    /// projection is fully sparse — gather `ρ`'s support against the matching CSR rows into
    /// rank-keyed `(j, ρ_r·a_rj)` products, sort, and sum each column's run, touching only
    /// `O(T log T)` work for `T = Σ |row_r|, r ∈ supp ρ` instead of sweeping all of `[A | −I]`.
    /// The rank keys make every `α_j` sum in the dense sweep's exact storage order — for any
    /// column ordering — and the `ρ[r] ≠ 0` skip is preserved, so the result is **bit-identical**
    /// (the debug gate below asserts it per pivot). When ρ's support is too dense for the sort to
    /// pay (the [`DENSITY_DEN`] switch; `25fv47`), the phase-1 guarded column sweep runs instead
    /// — same bits either way. `α` is zeroed in `O(touched)` from the previous scatter's record.
    pub(super) fn compute_pivot_row(&mut self, row: usize, alpha: &mut [f64]) {
        // BTRAN solves Bᵀ ρ = e_row — a single-nonzero (hyper-sparse) RHS — leaving ρ in `rho_buf`.
        self.btran_leaving_row(row);
        self.project_pivot_row(alpha);
    }

    /// BTRAN the leaving row's unit RHS `e_row` into `rho_buf` (`ρ = B⁻ᵀe_row`, the pivotal row of
    /// `B⁻¹`) and return the **exact** DSE weight `ρᵀρ = ‖B⁻ᵀe_row‖²`. This is the cheap half of
    /// [`compute_pivot_row`](Self::compute_pivot_row) — used on its own by the CHUZR write-back-on-select
    /// validation, which needs the exact weight of a *candidate* leaving row without the (more
    /// expensive) full pivot-row projection. The accepted candidate reuses the `ρ` left in `rho_buf`
    /// for [`project_pivot_row`](Self::project_pivot_row), so no BTRAN is repeated.
    pub(super) fn btran_leaving_row(&mut self, row: usize) -> f64 {
        self.e_buf.clear();
        self.e_buf.push(row, 1.0);
        self.orchestrator
            .btran_sparse(&self.basis_fact, &self.e_buf, &mut self.rho_buf);
        let rho = &self.rho_buf.values;
        let mut rho_sq = 0.0;
        for &i in &self.rho_buf.index {
            let r = rho[i as usize];
            rho_sq += r * r;
        }
        rho_sq
    }

    /// Project the pivotal row `α_j = ρᵀ a_j` for the `ρ` currently in `rho_buf` (from a prior
    /// [`btran_leaving_row`](Self::btran_leaving_row)) into `alpha`. The expensive half of the pivot row.
    pub(super) fn project_pivot_row(&mut self, alpha: &mut [f64]) {
        let rho = &self.rho_buf.values;
        let sparse_rho = self.rho_buf.index.len() * DENSITY_DEN <= self.m;
        match &self.row_view {
            Some(view) if sparse_rho => {
                // Restore alpha's all-zero-off-support invariant: clear only what the previous
                // scatter wrote — or everything, once, if a dense sweep last filled it.
                if self.alpha_dense {
                    alpha.fill(0.0);
                    self.alpha_dense = false;
                } else {
                    for &j in &self.alpha_touched {
                        alpha[j as usize] = 0.0;
                    }
                }
                self.alpha_touched.clear();
                // Gather the touched products, keyed by (column, within-column rank).
                self.scatter_buf.clear();
                for &r in &self.rho_buf.index {
                    let rr = rho[r as usize];
                    if rr == 0.0 {
                        continue; // same skip as the dense sweep's guard (explicit-zero support)
                    }
                    for k in view.ptr[r as usize]..view.ptr[r as usize + 1] {
                        let key = (u64::from(view.col[k]) << RANK_BITS) | u64::from(view.rank[k]);
                        self.scatter_buf.push((key, rr * view.val[k]));
                    }
                }
                // Sort, then sum each column's run in rank (= storage) order — the dense sweep's
                // exact addition sequence. Keys are unique, so the unstable sort is total.
                self.scatter_buf.sort_unstable_by_key(|&(key, _)| key);
                let mut k = 0;
                while k < self.scatter_buf.len() {
                    let j = (self.scatter_buf[k].0 >> RANK_BITS) as usize;
                    let mut s = 0.0;
                    while k < self.scatter_buf.len()
                        && (self.scatter_buf[k].0 >> RANK_BITS) as usize == j
                    {
                        s += self.scatter_buf[k].1;
                        k += 1;
                    }
                    alpha[j] = s;
                    #[allow(clippy::cast_possible_truncation)] // j came from a u32 column index
                    self.alpha_touched.push(j as u32);
                }
            }
            _ => {
                // Phase-1 path (no row-view, or ρ too dense for the scatter to pay): α_j = ρᵀ a_j
                // over the sparse columns of [A | −I], skipping rows where ρ is zero. `ρ.values`
                // is dense (O(1) read) and zero off its support, so the guard drops the dead
                // multiplies. Every entry is overwritten, so the touched record is irrelevant —
                // flag the full write for the next scatter's clear instead.
                for (j, aj) in alpha.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for &(r, v) in &self.cols[j] {
                        let rr = rho[r];
                        if rr != 0.0 {
                            s += rr * v;
                        }
                    }
                    *aj = s;
                }
                self.alpha_touched.clear();
                self.alpha_dense = true;
            }
        }

        // Debug-only bit-stability gate: the scatter must reproduce the dense column sweep
        // exactly (to the bit, including signed zeros) — same playbook as the #15 ColStats gate.
        #[cfg(debug_assertions)]
        for (j, col) in self.cols.iter().enumerate() {
            let mut s = 0.0;
            for &(r, v) in col {
                let rr = rho[r];
                if rr != 0.0 {
                    s += rr * v;
                }
            }
            debug_assert!(
                alpha[j].to_bits() == s.to_bits(),
                "sparse pivot-row projection drifted from the dense sweep at α_{j}: {} vs {}",
                alpha[j],
                s
            );
        }
    }

    // --- Pivot application -----------------------------------------------------------------

    /// Apply a step of length `t` in direction `dir` for entering variable `q`. If `leave` is
    /// `None`, the entering variable performed a bound flip (no basis change). Otherwise the basic
    /// variable in row `leave.0` leaves to bound `leave.2` and `q` enters the basis there.
    ///
    /// Returns false only on a non-progressing degenerate situation that the caller treats as done.
    pub(super) fn apply_step(
        &mut self,
        q: usize,
        dir: f64,
        t: f64,
        col: &[f64],
        leave: Option<(usize, f64, NonbasicAt)>,
    ) -> bool {
        // Update primal values: entering moves by dir*t, each basic by −dir*col[i]*t.
        if t != 0.0 {
            self.x[q] += dir * t;
            for (i, &ci) in col.iter().enumerate() {
                self.x[self.basis[i]] -= dir * ci * t;
            }
        }

        match leave {
            None => {
                // Bound flip: q stays nonbasic but switches bound side.
                let new_at = if dir > 0.0 {
                    NonbasicAt::Upper
                } else {
                    NonbasicAt::Lower
                };
                self.x[q] = self.nonbasic_value(q, new_at);
                self.status[q] = VarStatus::Nonbasic(new_at);
                true
            }
            Some((row, _pivot, at)) => {
                let leaving = self.basis[row];
                // Snap the leaving variable exactly onto its bound and mark its status.
                self.x[leaving] = self.nonbasic_value(leaving, at);
                self.status[leaving] = VarStatus::Nonbasic(at);
                // q enters the basis in this row.
                self.basis[row] = q;
                self.status[q] = VarStatus::Basic;
                // Update the factorization with the product-form (eta) update around the pivot
                // (`col` is the pre-pivot FTRAN image `B⁻¹ a_q`, so `col[row]` is the pivot).
                // A singular update or a full eta file triggers a refactorize from the new basis.
                let updated = self.basis_fact.update(row, col, &self.cols[q]);
                self.ft_update_rejected = !updated; // #844 sustain reads this at the sweep decision
                if !updated || self.basis_fact.needs_refactorize() {
                    // Eta budget hit or a singular update: count this trigger (diagnostics only),
                    // then rebuild. This is the frequency Forrest–Tomlin cuts.
                    self.eta_budget_refactorizes += 1;
                    self.refactorize_basis();
                    if self.singular_basis {
                        // Singular refactorize (#210): `u_rows` is empty — do NOT call
                        // `recompute_basic_values` (it would FTRAN on a broken factorization).
                        // Return `true` so the pivot is recorded (the loop checks `singular_basis`
                        // at its next iteration and exits with `IterationLimit`).
                        return true;
                    }
                    self.recompute_basic_values();
                } else if self.basis_fact.eta_count()
                    >= self
                        .basis_fact
                        .eta_budget()
                        .saturating_sub(XB_RESYNC_MARGIN)
                        .max(RESIDUAL_CHECK_MIN_ETAS)
                {
                    // Long-chain resync: the incremental `x_B` update accumulates enough round-off
                    // drift in the final `XB_RESYNC_MARGIN` pivots before a forced rebuild to
                    // corrupt the ratio test into a false `Infeasible`/`Unbounded` on an
                    // ill-conditioned, budget-capped solve (#186). Resync every pivot in that
                    // window; count it so a gate can assert the guard demonstrably fired (same
                    // pattern as `residual_refactorizes` for #42).
                    self.xb_resyncs += 1;
                    self.recompute_basic_values();
                } else if self.iters.is_multiple_of(64) {
                    // Periodic resync: cheap common-case path — every 64 pivots on a short chain.
                    self.recompute_basic_values();
                }
                true
            }
        }
    }

    // --- Linear algebra against the basis (through the pluggable factorization) ------------

    /// FTRAN: solve `B d = a_q`, returning `d = B⁻¹ a_q` (the entering column in the basis).
    pub(super) fn ftran_col(&self, q: usize) -> Vec<f64> {
        let mut a = vec![0.0; self.m];
        for &(row, val) in &self.cols[q] {
            a[row] = val;
        }
        let mut out = vec![0.0; self.m];
        self.orchestrator.ftran(&self.basis_fact, &a, &mut out);
        out
    }

    /// The FTRAN residual `‖B·col − a_q‖∞` for the entering column `q` and its FTRAN image `col`.
    /// Zero in exact arithmetic; it grows as the product-form eta chain accumulates round-off, so it
    /// is the drift signal for a refactorize (lp-numerics, numerical-stability).
    ///
    /// `B·col = Σ_i col[i]·(column of the variable basic in row i)`; subtract `a_q` and take the max
    /// magnitude. Sparse in both the basis columns and `a_q`.
    fn ftran_residual(&self, q: usize, col: &[f64]) -> f64 {
        // Accumulate B·col over the basic columns.
        let mut bx = vec![0.0; self.m];
        for (i, &ci) in col.iter().enumerate() {
            if ci != 0.0 {
                for &(row, val) in &self.cols[self.basis[i]] {
                    bx[row] += val * ci;
                }
            }
        }
        // Subtract a_q (the entering column).
        for &(row, val) in &self.cols[q] {
            bx[row] -= val;
        }
        bx.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    }

    /// If the entering column's FTRAN has drifted past [`REFACTOR_RESIDUAL_TOL`] (checked every
    /// [`RESIDUAL_CHECK_EVERY`] pivots), rebuild the factorization, resync the basic values, and
    /// recompute `col` against the fresh factors. Returns the column to use for the pivot — refreshed
    /// when a refactorize happened, otherwise the original. This is the conditioning-adaptive
    /// refactorize trigger (basis-factorization): it lets the eta chain run long on
    /// well-conditioned bases yet rebuilds early on ill-conditioned ones, before the drift can
    /// mislead the ratio-test into a false unbounded.
    pub(super) fn refactorize_if_drifted(&mut self, q: usize, col: Vec<f64>) -> Vec<f64> {
        // Skip while the eta chain is too short to have drifted, or off the check cadence.
        if self.basis_fact.eta_count() < RESIDUAL_CHECK_MIN_ETAS
            || !self.iters.is_multiple_of(RESIDUAL_CHECK_EVERY)
        {
            return col;
        }
        if self.ftran_residual(q, &col) <= REFACTOR_RESIDUAL_TOL {
            return col;
        }
        // The drift trigger fired: count it (diagnostics only) before rebuilding.
        self.residual_refactorizes += 1;
        self.refactorize_basis();
        if self.singular_basis {
            // Singular refactorize (#210): return the old column — the loop will see
            // `singular_basis = true` at its next iteration check and exit gracefully with
            // `IterationLimit` before any further LU access on the broken factorization.
            return col;
        }
        self.recompute_basic_values();
        self.ftran_col(q)
    }

    /// BTRAN: solve `Bᵀ y = c_B`, returning the dual vector `y = (B⁻¹)ᵀ c_B`.
    pub(super) fn btran(&self, cost: &[f64]) -> Vec<f64> {
        // c_B[i] = cost of the variable basic in row i.
        let mut cb = vec![0.0; self.m];
        for (i, cbi) in cb.iter_mut().enumerate() {
            *cbi = cost[self.basis[i]];
        }
        let mut y = vec![0.0; self.m];
        self.orchestrator.btran(&self.basis_fact, &cb, &mut y);
        y
    }

    // --- Finalization ----------------------------------------------------------------------

    /// Package the structural solution and objective in the model's original sense.
    pub(super) fn finish(mut self, status: Status) -> Solution {
        // #581 τ-tax wall attribution: total nanos in the DSE `τ = B⁻¹ρ` FTRAN. Divide by the solve's
        // `stats.wall_secs` for the τ-FTRAN's fraction of wall (the prize-size the density profile can't
        // give). Printed alongside the `ftran-profile` histogram; compiles out of a default build.
        #[cfg(feature = "ftran-profile")]
        eprintln!("ftran-profile: tau_ftran_nanos={}", self.tau_ftran_nanos);
        #[cfg(feature = "ftran-profile")]
        eprintln!(
            "ftran-profile: validation_btran_nanos={}",
            self.validation_btran_nanos
        );
        #[cfg(feature = "ftran-profile")]
        eprintln!(
            "ftran-profile: dse_recompute_nanos={}",
            self.dse_recompute_nanos
        );
        // Per-recompute distribution: does the recompute cost hide a FAT TAIL (a few late/expensive
        // recomputes dominate) — the #11-sustain "which recomputes does it drop" question.
        #[cfg(feature = "ftran-profile")]
        {
            let mut s = self.dse_recompute_samples.clone();
            s.sort_unstable();
            let n = s.len();
            let pct = |p: f64| -> u64 {
                if n == 0 {
                    0
                } else {
                    s[(((n as f64 - 1.0) * p).round() as usize).min(n - 1)]
                }
            };
            eprintln!(
                "ftran-profile: dse_recompute_count={n} per_call_ns min={} p50={} p90={} p99={} max={}",
                s.first().copied().unwrap_or(0),
                pct(0.50),
                pct(0.90),
                pct(0.99),
                s.last().copied().unwrap_or(0),
            );
            // The full per-call sequence (call order), so the LATE-vs-early split is visible.
            eprintln!(
                "ftran-profile: dse_recompute_seq_ns={:?}",
                self.dse_recompute_samples
            );
        }
        // LANE-2 (#15/#581): entering-column FTRAN wall + per-op cost (÷ calls). The ~13%-of-wall
        // genuine per-pivot solve — direct-timed so it can be compared per-op to HiGHS `kSimplexNlaFtran`.
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        {
            let calls = self.entering_ftran_calls;
            let per_op = self.entering_ftran_nanos.checked_div(calls).unwrap_or(0);
            eprintln!(
                "ftran-profile: entering_ftran_nanos={} calls={calls} per_op_ns={per_op}",
                self.entering_ftran_nanos
            );
        }
        // LANE-2 (#15/#581): from-scratch LU factorize wall + per-rebuild cost + distribution. The
        // ~21%-of-wall fresh bucket — direct-timed so the per-rebuild cost can be compared to HiGHS
        // `INVERT`. `factorize_samples.len()` is the true rebuild count (== `refactorizes`).
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        {
            let mut s = self.factorize_samples.clone();
            s.sort_unstable();
            let n = s.len();
            let pct = |p: f64| -> u64 {
                if n == 0 {
                    0
                } else {
                    s[(((n as f64 - 1.0) * p).round() as usize).min(n - 1)]
                }
            };
            let per_rebuild = self.factorize_nanos.checked_div(n as u64).unwrap_or(0);
            eprintln!(
                "ftran-profile: factorize_nanos={} rebuilds={n} per_rebuild_ns={per_rebuild} \
                 min={} p50={} p90={} p99={} max={}",
                self.factorize_nanos,
                s.first().copied().unwrap_or(0),
                pct(0.50),
                pct(0.90),
                pct(0.99),
                s.last().copied().unwrap_or(0),
            );
            eprintln!(
                "ftran-profile: factorize_seq_ns={:?}",
                self.factorize_samples
            );
        }
        // #196 HOOK 2: the DSE weights (row-indexed ‖B⁻ᵀeᵢ‖²) the dual maintained, `Some` only under
        // dual + steepest (`dse_weight` is empty otherwise), and the final basis. Diagnostics only.
        let dse_weights = if self.dse_weight.is_empty() {
            None
        } else {
            Some(self.dse_weight.clone())
        };
        let basic_vars = self.basis.clone();
        // #925 surface 3: the complete per-variable status — the warm-start state (`basic_vars`
        // alone loses which bound each nonbasic boxed variable sits at). One O(ntot) map at
        // termination, never per-iteration.
        let var_status: Vec<crate::solution::BasisStatus> = self
            .status
            .iter()
            .map(|s| match s {
                VarStatus::Basic => crate::solution::BasisStatus::Basic,
                VarStatus::Nonbasic(NonbasicAt::Lower) => {
                    crate::solution::BasisStatus::NonbasicLower
                }
                VarStatus::Nonbasic(NonbasicAt::Upper) => {
                    crate::solution::BasisStatus::NonbasicUpper
                }
                VarStatus::Nonbasic(NonbasicAt::Zero) => crate::solution::BasisStatus::NonbasicFree,
            })
            .collect();
        // #925 surface-3 consistency: `var_status` (the flat per-variable statement) and
        // `basic_vars` (the ordered row→variable map) are two views of one basis and must agree —
        // exactly `basic_vars.len()` variables carry `Basic`, and every variable named in
        // `basic_vars` is one of them. Debug-only: a divergence here is an export desync that would
        // corrupt a warm-start restore, not a benign numerical drift.
        #[cfg(debug_assertions)]
        {
            use crate::solution::BasisStatus;
            let basic_count = var_status
                .iter()
                .filter(|&&s| s == BasisStatus::Basic)
                .count();
            debug_assert_eq!(
                basic_count,
                basic_vars.len(),
                "var_status has {basic_count} Basic entries but basic_vars has {} rows",
                basic_vars.len()
            );
            for (row, &var) in basic_vars.iter().enumerate() {
                debug_assert_eq!(
                    var_status[var],
                    BasisStatus::Basic,
                    "basic_vars[{row}] = variable {var} is not Basic in var_status"
                );
            }
        }
        match status {
            Status::Optimal => {
                // One clean resync to remove accumulated round-off before reporting.
                self.recompute_basic_values();
                let x: Vec<f64> = self.x[..self.n].to_vec();
                let objective = self.report_objective(&x);
                Solution {
                    status,
                    objective,
                    x,
                    iters: self.iters,
                    residual_refactorizes: self.residual_refactorizes,
                    eta_budget_refactorizes: self.eta_budget_refactorizes,
                    refactorizes: self.refactorizes,
                    lu_fill_peak: self.lu_fill_peak,
                    lu_fill_sum: self.lu_fill_sum,
                    xb_resyncs: self.xb_resyncs,
                    singular_repairs: self.singular_repairs,
                    other_refactorizes: self.other_refactorizes,
                    dse_rechooses: self.dse_rechooses,
                    dse_recomputes: self.dse_recomputes,
                    dse_batched_recomputes: self.dse_batched_recomputes,
                    dse_refactor_sweeps: self.dse_refactor_sweeps,
                    positive_edge_overrides: self.positive_edge_overrides,
                    #[cfg(feature = "stats")]
                    validation_btran_count: self.validation_btran_count,
                    #[cfg(feature = "stats")]
                    validation_btran_support_sum: self.validation_btran_support_sum,
                    #[cfg(feature = "stats")]
                    validation_btran_sparse_routable: self.validation_btran_sparse_routable,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_calls: self.chuzr_sweep_calls,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_nanos: self.chuzr_sweep_nanos,
                    dual_cycle_breaks: self.dual_cycle_breaks,
                    bound_flips: self.bound_flips,
                    bound_flip_steps: self.bound_flip_steps,
                    bound_flip_phase1_fell_back: self.bound_flip_phase1_fell_back,
                    bound_flip_handoff_iters: self.bound_flip_handoff_iters,
                    farkas_ray: None,
                    phases: self.phases,
                    dse_weights,
                    basic_vars,
                    var_status,
                }
            }
            Status::Infeasible | Status::Unbounded | Status::IterationLimit => {
                // On a dual-concluded `Infeasible`, materialize the Farkas ray from the seed — one
                // BTRAN here, nothing per-iteration (`dual-phase-1`). `None` for every other path.
                let farkas_ray = self.farkas_ray_from_seed();
                Solution {
                    status,
                    objective: f64::NAN,
                    x: self.x[..self.n].to_vec(),
                    iters: self.iters,
                    residual_refactorizes: self.residual_refactorizes,
                    eta_budget_refactorizes: self.eta_budget_refactorizes,
                    refactorizes: self.refactorizes,
                    lu_fill_peak: self.lu_fill_peak,
                    lu_fill_sum: self.lu_fill_sum,
                    xb_resyncs: self.xb_resyncs,
                    singular_repairs: self.singular_repairs,
                    other_refactorizes: self.other_refactorizes,
                    dse_rechooses: self.dse_rechooses,
                    dse_recomputes: self.dse_recomputes,
                    dse_batched_recomputes: self.dse_batched_recomputes,
                    dse_refactor_sweeps: self.dse_refactor_sweeps,
                    positive_edge_overrides: self.positive_edge_overrides,
                    #[cfg(feature = "stats")]
                    validation_btran_count: self.validation_btran_count,
                    #[cfg(feature = "stats")]
                    validation_btran_support_sum: self.validation_btran_support_sum,
                    #[cfg(feature = "stats")]
                    validation_btran_sparse_routable: self.validation_btran_sparse_routable,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_calls: self.chuzr_sweep_calls,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_nanos: self.chuzr_sweep_nanos,
                    dual_cycle_breaks: self.dual_cycle_breaks,
                    bound_flips: self.bound_flips,
                    bound_flip_steps: self.bound_flip_steps,
                    bound_flip_phase1_fell_back: self.bound_flip_phase1_fell_back,
                    bound_flip_handoff_iters: self.bound_flip_handoff_iters,
                    farkas_ray,
                    phases: self.phases,
                    dse_weights,
                    basic_vars,
                    var_status,
                }
            }
        }
    }

    /// Reconstruct the Farkas ray `y = sign·B⁻ᵀ e_row` from the [`farkas_seed`](Self::farkas_seed)
    /// recorded when the dual loop declared the primal infeasible — a single unit BTRAN (the same
    /// `ρ` shape the loop forms every iteration), signed. `None` when no seed was set (the primal
    /// driver, or a non-dual conclusion). The ray proves `yᵀA ≤ 0 < yᵀb` ([[lp-duality]]); the caller
    /// validates it with [`farkas_ray_is_valid`].
    fn farkas_ray_from_seed(&self) -> Option<Vec<f64>> {
        let (row, sign) = self.farkas_seed?;
        let mut e = vec![0.0; self.m];
        e[row] = 1.0;
        let mut y = vec![0.0; self.m];
        self.orchestrator.btran(&self.basis_fact, &e, &mut y);
        for yi in &mut y {
            *yi *= sign;
        }
        Some(y)
    }

    /// Objective `cᵀx + c₀` in the model's **original** sense.
    fn report_objective(&self, x: &[f64]) -> f64 {
        let dot: f64 = self.lp.obj.iter().zip(x).map(|(&c, &xj)| c * xj).sum();
        dot + self.lp.obj_offset
    }
}
