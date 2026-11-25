//! The **driver spine** carved out of the `Solver` loop: the top-level `run`
//! dispatch, the basis-state maintenance that is *not* driver-agnostic (`refactorize_basis` and
//! its DSE/anti-cycling resets, `rehash_basis`, `repair_singular_basis`), `apply_step`, the
//! residual-triggered refactorize, and result packaging (`finish`, Farkas-ray extraction). These
//! are additional `impl Solver` methods; the primal/dual drivers in the sibling modules call the
//! shared plumbing through `pub(super)`.
//!
//! The plumbing that touches **only** driver-agnostic state — the FTRAN/BTRAN wrappers, the
//! pivot-row BTRAN + projection, the basic-value resync, the nonbasic-bound helpers — lives on
//! [`SimplexCore`] instead (`core.rs`, Phase 4), reached as `self.core.…`. What stays here is
//! exactly what still reaches into a driver's own state.

use super::*;
use crate::lp::unchecked::IndexUnchecked;

/// The objective share the exact final cleanup is owed at: a relative 1e-9, a thousand times
/// below the 1e-6 at which two runs' optima are told apart.
const EXACT_CLEANUP_GAIN: f64 = 1e-9;

/// The exact final cleanup prices at this share of each column's tolerance: a millionth, so a
/// reduced cost of `1e-13` on a unit column still enters, and round-off below it does not.
pub(super) const EXACT_CLEANUP_TOL_FACTOR: f64 = 1e-6;

/// The most pivots the exact final cleanup may take before the ordinary cleanup re-reads the point.
const EXACT_CLEANUP_PIVOTS: u64 = 1_000;

impl<'a> Solver<'a> {
    /// Drive the solve and package the result in the model's original sense.
    pub(super) fn run(mut self) -> Solution {
        // Trivial model (no rows): the optimum is each variable pushed to its best finite bound.
        if self.core.m == 0 {
            return self.solve_no_rows();
        }

        // primal start-construction (crash), default-off + primal-only. When armed, seat
        // structural columns into the starting basis before the first factorization (init the
        // nonbasic bound seats first — the crash reads them), then fall through to the shared
        // factorize + recompute below. The dual carry and the no-crash primal never enter this
        // branch, so their startup sequence stays byte-identical to the pre-path.
        let crashed = self.core.opts.driver == Driver::Primal && self.core.opts.start_crash;
        if crashed {
            self.core.init_nonbasic_at_bounds();
            self.core.crash_seated = self.construct_crash_start();
            // arm the crash-abandon guard so a singular crash basis skips the O(m³)
            // repair (unbounded, 97s on seymour) and is abandoned to the all-logical start instead.
            self.core.startup_no_repair = true;
        }

        // Factorize the starting basis (`B = −I` for the all-logical / no-crash start, else the
        // crash basis) before the first solve. The all-logical `B = −I` is never singular, so
        // `singular_basis` can only be set there by a code bug (e.g. a column that lacks its own
        // slack entry) — a hard failure. A crash basis, unlike `B = −I`, *can* be singular; under the
        // guard a singular crash basis is abandoned (below), never repaired.
        // setup attribution (feature `iter-profile`): the first factorization's own wall,
        // printed once — the other half of the form-build vs first-LU split (see the construct
        // timer in `mod.rs`'s run! macro).
        #[cfg(feature = "iter-profile")]
        let sp_first_lu = std::time::Instant::now();
        self.refactorize_basis();
        #[cfg(feature = "iter-profile")]
        eprintln!(
            "setup-profile: first_factorize_nanos={}",
            sp_first_lu.elapsed().as_nanos()
        );
        self.core.startup_no_repair = false; // the guard is startup-only
        if crashed {
            if self.core.singular_basis {
                // abandon-to-all-slack: the crash basis was singular — a mis-route onto a
                // non-network shape. Discard the crash and restart from the all-logical basis (a
                // plain primal solve: same optimum, bounded time, no exact repair). `crash_seated`
                // stays as recorded (the crash fired); `crash_abandoned` flags it was discarded.
                self.core.singular_basis = false;
                self.core.crash_abandoned = true;
                self.abandon_to_all_logical();
            }
        } else {
            assert!(
                !self.core.singular_basis,
                "startup refactorize on the all-logical basis (B = −I) returned singular — \
                 this is a code bug: the logical basis is always nonsingular"
            );
            // Park every nonbasic structural/logical variable at a finite bound (or 0 if free), then
            // set the basic logicals to satisfy `A x − I s = 0`. (The crash path already seated the
            // nonbasic bounds above.)
            self.core.init_nonbasic_at_bounds();
        }
        self.core.recompute_basic_values();

        // pre-loop resource-limit check (the contract bug — every driver path): the startup
        // setup above (crash construction, factorize, abandon-reset) runs *outside* the simplex
        // loops, which are the only places `hit_resource_limit` was consulted. So a solve whose
        // `--time-limit`/`--max-iters` is already spent by the time the loops would start must bail
        // here, before dispatch — otherwise the resource cap is not honored on the pre-loop path.
        if self.hit_resource_limit() {
            return self.finish(Status::IterationLimit);
        }

        // Dual driver: keep the basis dual-feasible and drive out primal infeasibility. The
        // cold all-logical basis is generally **not** dual-feasible, so dual **phase 1** first
        // makes it dual-feasible by cost-shifting; then the phase-2 spine
        // drives out primal infeasibility. After phase 2 reaches the *shifted* optimum (a
        // primal-feasible basis) the shift is removed and a short primal phase 2 re-optimizes under the
        // true costs — the clean handoff. (Warm starts skip phase 1; the parent basis is already
        // dual-feasible — the B&B hot path, a later sub-issue.)
        if self.core.opts.driver == Driver::Dual {
            // Bound-flip phase 1: the dual reaches dual feasibility on a synthetic-bound
            // subproblem with its own pivots — no cost shift, so no post-handoff primal cleanup. It
            // runs the phase-2 spine internally (on the synthetic problem) before restoring the true
            // bounds and returns the *true-problem* status directly.
            // The phase-1 component's `bound_flip_phase1` capability decides, once per solve.
            // Cold-start census (always — one O(ntot) pass; the route reads it, the stats report it).
            self.phase1_coldstart_census();
            // `Options::phase1_auto_shift_share`: send the solve to the cost-shift phase 1 when the
            // wrong-signed columns are almost all flippable — the shifted-cost problem then sits
            // next to the true one (a handful of shifts, a short primal cleanup) and the bound-flip
            // carry's synthetic-subproblem solve + post-handoff probing is the tax being routed
            // around (neos-662469: 0.75 s -> 0.49 s). A cell whose census is mostly shiftable keeps
            // the carry (mcsched: the cost-shift primal cleanup grinds).
            let route_costshift = self.phase1_route_costshift();
            self.dual.phase1_routed_costshift = route_costshift;
            if self.dual.caps.bound_flip_phase1 && !route_costshift {
                self.progress_phase(Some(ProgressPhase::DualPhase1));
                let snap = self.phase_snap();
                let status = self.dual_phase1_bound_flip();
                self.core.phases.phase1 = self.phase_delta(snap);
                // Robustness fallback: bound-flip phase 1 either could not establish a
                // dual-feasible handoff (the degenerate small/boxed synthetic-stall pathology) or
                // its post-handoff true-bounds loop degenerate-ground past the early-abandon
                // budget (assignment / QAP roots) — both never on the broad-9, see
                // `dual_phase1_bound_flip`. Re-run this solve via the robust cost-shifting phase 1
                // instead of surfacing a false IterationLimit. Reset the cold all-logical basis
                // (refactorize + re-seat) so the cost-shift path starts clean, then fall through to it.
                if self.dual.bound_flip_phase1_fell_back {
                    // the abandoned attempt's phase (the post-handoff loop, when its budget
                    // tripped) ends here, before the reset below rewrites the state it reports.
                    self.progress_phase(None);
                    // capture the abandoned attempt BEFORE the reset below erases it. This is
                    // the only instant at which both halves are still live — `phases.phase1` was set
                    // three lines up and spans exactly this attempt, and `core.iters` is its pivot
                    // count; the retry is about to overwrite the first and zero the second, which is
                    // how mushroom-best's 1.13 s once got booked as form-build cost.
                    self.dual.phase1_abandoned_wall_secs = self.core.phases.phase1.wall_secs;
                    self.dual.phase1_abandoned_iters = self.core.iters;
                    // The abandoned bound-flip attempt was a strategy choice, not progress toward the
                    // answer — the cost-shift retry is a *fresh* solve of the same LP. Reset the
                    // iteration count so the resource cap (and the Bland trigger) measure the chosen
                    // strategy's work, not the discarded attempt's: without this the cost-shift
                    // path would inherit the budget the bound-flip grind already spent and could hit a
                    // false cap immediately. `cost` is untouched by bound-flip (it only flips bounds,
                    // restored above), so there is no shift/perturbation to strip here.
                    self.core.iters = 0;
                    // the fallback reset is an *uncategorized* refactorize (neither
                    // residual / eta-budget / singular-repair) — count it so the choke-point total
                    // partitions exactly.
                    self.core.other_refactorizes += 1;
                    self.refactorize_basis();
                    assert!(
                        !self.core.singular_basis,
                        "cost-shift fallback: the all-logical basis (B = -I) is never singular"
                    );
                    self.core.init_nonbasic_at_bounds();
                    self.core.recompute_basic_values();
                    // fall through to the cost-shifting phase-1 path below.
                } else {
                    // `phase1_bound_flip` may conclude on the synthetic subproblem (unbounded ⇒ a free
                    // var stays dual-infeasible at true costs ⇒ primal unbounded; iteration limit; or a
                    // singular mid-solve). A conclusive status stands; on a dual-feasible handoff it runs
                    // the true-bounds phase-2 spine itself and returns its status. Its optimum is
                    // read once more for the objective error the tolerance lets through, as the
                    // cost-shift path's cleanup is (`exact_cleanup`).
                    let status =
                        if status == Status::Optimal && self.cleanup_leaves_objective_error() {
                            self.exact_cleanup()
                        } else {
                            status
                        };
                    return self.finish(status);
                }
            }
            // the cost-shifting phase 1 — the routed choice, or the retry of an abandoned
            // bound-flip attempt, whose phase this boundary ends.
            self.progress_phase(Some(ProgressPhase::DualPhase1));
            let snap = self.phase_snap();
            let mut shift = self.dual_phase1();
            self.core.phases.phase1 = self.phase_delta(snap);
            // perturb the (shifted) costs toward dual feasibility to break degeneracy — only when
            // the basis is not near-optimal. The maintained reduced costs (if any) are recomputed at the
            // phase-2 loop top, so the perturbed costs are picked up there.
            let perturbed = self.dual_apply_perturbation();
            if perturbed {
                self.dual.dual_d_valid = false;
            }
            self.progress_phase(Some(ProgressPhase::DualPhase2));
            let snap = self.phase_snap();
            let mut status = self.dual_phase2();
            let had_shift = shift.iter().any(|&s| s != 0.0);
            // remove the phase-1 cost shift AND the perturbation/in-loop shifts on the
            // dual's own terms — bounded strip → repair (flip boxed wrong signs, re-shift
            // one-sided/free) → re-solve rounds, so the primal cleanup below inherits at most a
            // small residual instead of the whole stripped basis. The grind this kills is mostly
            // the PERTURBATION strip's tail, not the phase-1 shift's (the census: mcsched
            // shifts one column and ground 296 988 primal pivots to the cap). The rounds leave
            // `shift` all-zero and `perturb` empty, so the one-shot strips below are then no-ops;
            // with the off-switch (`lp.simplex.method.dual.phase1.costshift.strip = false`) they are the whole strip, unchanged.
            if status == Status::Optimal
                && (had_shift || !self.dual.perturb.is_empty())
                && self.core.opts.costshift_strip
            {
                status = self.dual_strip_shift_rounds(&mut shift);
            }
            self.core.phases.dual_loop = self.phase_delta(snap);
            // A conclusive non-optimal status (infeasible / iteration limit) stands — but the
            // perturbation MUST be stripped first (declaring on a perturbed basis is a false status:
            // strip before declaring). The shift strip is harmless on a non-Optimal exit; the
            // perturbation strip is mandatory.
            if status != Status::Optimal {
                self.dual_strip_perturbation();
                return self.finish(status);
            }
            // Remove the phase-1 cost shift **and** the perturbation, then re-optimize at the true
            // costs from the now primal-feasible basis. With neither shift nor perturbation this is a
            // no-op handoff; otherwise the primal finishes in a few cleanup pivots (the basis is already
            // primal-feasible — for perturbation the cleanup removes the small directed dual
            // infeasibilities the strip exposes, mirroring HiGHS's own post-strip cleanup).
            if had_shift {
                for (c, s) in self.core.cost.iter_mut().zip(&shift) {
                    *c -= s;
                }
            }
            // phase 2 may have shifted costs even when no perturbation was applied (a
            // wrong-signed entering variable, or a recompute repair); a non-empty record means the
            // costs the loop optimized were not the true ones, so the cleanup below is owed.
            let shifted = !self.dual.perturb.is_empty();
            self.dual_strip_perturbation();
            // even an unshifted, unperturbed dual optimum is read once more at the
            // per-variable tolerance — a wide-reach column's tolerance-level reduced cost is an
            // objective error the cleanup removes.
            if had_shift || perturbed || shifted || self.final_dual_infeasibility_count() > 0 {
                // path trace: what the primal cleanup is handed — the wrong signs at the
                // absolute tolerance and at the per-variable one, and the objective it starts from.
                #[cfg(feature = "iter-profile")]
                if std::env::var_os("EINHEIT_ITER_TRACE").is_some() {
                    self.trace_cleanup_entry();
                }
                self.progress_phase(Some(ProgressPhase::Cleanup));
                let snap = self.phase_snap();
                let mut status = self.phase2();
                if status == Status::Optimal && self.cleanup_leaves_objective_error() {
                    status = self.exact_cleanup();
                }
                self.core.phases.primal2 = self.phase_delta(snap);
                #[cfg(feature = "iter-profile")]
                if std::env::var_os("EINHEIT_ITER_TRACE").is_some() {
                    let obj: f64 = self
                        .core
                        .cost
                        .iter()
                        .zip(&self.core.x)
                        .map(|(c, x)| c * x)
                        .sum();
                    eprintln!("cleanup.exit iters={} obj={obj:.10e}", self.core.iters);
                }
                return self.finish(status);
            }
            return self.finish(status);
        }

        // Phase 1: minimize the sum of bound infeasibilities until primal feasible.
        self.progress_phase(Some(ProgressPhase::PrimalPhase1));
        let snap = self.phase_snap();
        let early = self.phase1();
        self.core.phases.phase1 = self.phase_delta(snap);
        if let Some(status) = early {
            return self.finish(status);
        }
        // Phase 2: optimize the true objective from a feasible basis.
        self.progress_phase(Some(ProgressPhase::PrimalPhase2));
        let snap = self.phase_snap();
        if self.core.opts.primal_perturb_at_entry {
            // widen the basics' bounds before the first pivot rather than after a stall; phase 2
            // takes them back once it prices nothing (`Options::primal_perturb_at_entry`).
            self.perturb_stall_bounds();
        }
        let status = self.phase2();
        self.core.phases.primal2 = self.phase_delta(snap);
        self.finish(status)
    }

    /// No-constraint model: optimize each variable independently within its box.
    pub(super) fn solve_no_rows(&self) -> Solution {
        use crate::lp::solution::BasisStatus;
        let mut x = vec![0.0; self.core.n];
        // with `m == 0` there is no basis — every variable is nonbasic at the bound the
        // objective pushes it to (`ntot = n`, zero `Basic` entries).
        let mut var_status = vec![BasisStatus::NonbasicFree; self.core.n];
        for j in 0..self.core.n {
            let c = self.core.cost[j];
            // Internal sense is minimization.
            if c > 0.0 {
                if self.core.lo[j].is_infinite() {
                    return self.unbounded(x);
                }
                x[j] = self.core.lo[j];
                var_status[j] = BasisStatus::NonbasicLower;
            } else if c < 0.0 {
                if self.core.hi[j].is_infinite() {
                    return self.unbounded(x);
                }
                x[j] = self.core.hi[j];
                var_status[j] = BasisStatus::NonbasicUpper;
            } else {
                // Zero cost: any feasible value; prefer a finite bound, else 0 (`Free`).
                x[j] = if self.core.lo[j].is_finite() {
                    var_status[j] = BasisStatus::NonbasicLower;
                    self.core.lo[j]
                } else if self.core.hi[j].is_finite() {
                    var_status[j] = BasisStatus::NonbasicUpper;
                    self.core.hi[j]
                } else {
                    0.0
                };
            }
        }
        let objective = self.core.report_objective(&x);
        Solution {
            status: Status::Optimal,
            stop_reason: StopReason::Concluded,
            stopped_by: None,
            objective,
            x,
            iters: 0,
            work: self.core.work_done(),
            residual_refactorizes: 0,
            drift_refactorizes: 0,
            work_clock_refactorizes: 0,
            amortized_clock_refactorizes: 0,
            pivot_threshold_escalations: 0,
            eta_budget_refactorizes: 0,
            refactorizes: 0,
            lu_fill_peak: 0,
            lu_fill_first: 0,
            lu_fill_sum: 0,
            xb_resyncs: 0,
            xb_adaptive_skips: 0,
            #[cfg(feature = "stats")]
            xb_lc_drift_max: 0.0,
            #[cfg(feature = "stats")]
            xb_lc_drift_buckets: [0; 6],
            #[cfg(feature = "stats")]
            xb_pp_drift_max: 0.0,
            #[cfg(feature = "stats")]
            xb_pp_drift_buckets: [0; 6],
            xfold_sparse_folds: 0,
            xb_periodic_resyncs: 0,
            xb_periodic_skips: 0,
            singular_repairs: 0,
            other_refactorizes: 0,
            col_ftran_sparse_routes: self.core.basis_fact.sparse_col_ftran_count(),
            col_obs_feeds: self.core.basis_fact.col_obs_feed_count(),
            adj_guard_relaxed_patches: self.core.basis_fact.adj_guard_relaxed_count(),
            append_updates: self.core.basis_fact.append_update_count(),
            packed_updates: self.core.basis_fact.packed_update_count(),
            anchor_updates: self.core.basis_fact.anchor_update_count(),
            shift_elim_updates: self.core.basis_fact.shift_elim_update_count(),
            shift_elim_entries: self.core.basis_fact.shift_elim_entry_count(),
            chuzr_set_scans: self.dual.chuzr_set_scans,
            chuzr_maintained_scans: self.dual.chuzr_maintained_scans,
            chuzr_list_scans: self.dual.chuzr_list_scans,
            chuzr_list_rebuilds: self.dual.chuzr_list_rebuilds,
            chuzr_list_refreshes: self.dual.chuzr_list_refreshes,
            chuzr_list_cutoff_rebuilds: self.dual.chuzr_list_cutoff_rebuilds,
            chuzr_taboo_rescans: self.dual.chuzr_taboo_rescans,
            dse_rechooses: 0,
            dse_recomputes: 0,
            dse_batched_recomputes: 0,
            dse_refactor_sweeps: 0,
            dse_exact_writes: 0,
            price_accumulate_projections: self.core.price_accumulate_projections,
            perturb_bound_flip_applied: 0,
            perturb_before_phase1_applied: 0,
            perturb_warm_entry_applied: 0,
            perturb_warm_entry_declined: 0,
            perturb_basic_applied: 0,
            perturb_nonbasic_applied: 0,
            crossing_cap_clamps: 0,
            bfrt_g1_absorb_skips: 0,
            crossing_cap_wide_ties: 0,
            absorbed_crossings: 0,
            absorb_sparse_candidate_walks: 0,
            absorb_standing_walks: 0,
            absorb_armed_at: None,
            absorb_once_deferred: 0,
            absorb_bounded_deferred: 0,
            reopt_pricer: None,
            reopt_form: None,
            primal_pair_flips: self.primal.pair_flips,
            primal_rhs_perturbed: self.primal.rhs_perturbed,
            reopt_race: None,
            reopt_race_work: None,
            reopt_budget_abort: None,
            reopt_root_restart: None,
            reopt_tau_abort: None,
            dual_entering_cost_shifts: 0,
            dual_recompute_flips: 0,
            dual_recompute_shifts: 0,
            dual_recompute_perturbations: 0,
            dual_small_pivot_rejects: 0,
            dual_unresolved_pivot_rejects: 0,
            dual_small_pivot_relaxed: false,
            hyper_cancels: 0,
            hyper_triangle_dense_legs: 0,
            solve_mark_walk_emits: 0,
            invert_single_pass_inverts: 0,
            dense_solve_lean_solves: 0,
            dense_solve_seeded_solves: 0,
            dual_strip_rounds: 0,
            dual_strip_flips: 0,
            exact_cleanup_pivots: 0,
            dual_choices_dropped_after_repair: 0,
            dual_strip_reshifts: 0,
            dual_phase1_stale_entries: 0,
            dual_phase1_strip_recomputes: 0,
            devex_iters: 0,
            devex_resets: 0,
            dse_abandoned: false,
            dse_abandon_iter: 0,
            positive_edge_overrides: 0,
            dual_bland_picks: 0,
            dual_ordinary_picks: 0,
            #[cfg(feature = "stats")]
            validation_btran_count: 0,
            #[cfg(feature = "stats")]
            bfrt_bp_total: 0,
            #[cfg(feature = "stats")]
            bfrt_bp_consumed: 0,
            #[cfg(feature = "stats")]
            bfrt_calls: 0,
            #[cfg(feature = "stats")]
            bfrt_bp_fixed: 0,
            #[cfg(feature = "stats")]
            bfrt_bp_fixed_logical: 0,
            #[cfg(feature = "stats")]
            bfrt_fixed_won_logical: 0,
            #[cfg(feature = "stats")]
            bfrt_scanned_total: 0,
            #[cfg(feature = "stats")]
            bfrt_scanned_fixed: 0,
            #[cfg(feature = "stats")]
            bfrt_fixed_won: 0,
            #[cfg(feature = "stats")]
            bfrt_g1_nonboxed: 0,
            #[cfg(feature = "stats")]
            bfrt_g1_absorb: 0,
            #[cfg(feature = "stats")]
            bfrt_multi_group: 0,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: 0,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: 0,
            #[cfg(feature = "stats")]
            validation_btran_routed_sparse: 0,
            #[cfg(feature = "stats")]
            dse_cost_tau_density: 0.0,
            #[cfg(feature = "stats")]
            dse_cost_ep_density: 0.0,
            #[cfg(feature = "stats")]
            dse_cost_aq_density: 0.0,
            #[cfg(feature = "stats")]
            dse_cost_ap_density: 0.0,
            #[cfg(feature = "stats")]
            dse_cost_costly_iters: 0,
            #[cfg(feature = "stats")]
            dse_cost_eval_iters: 0,
            #[cfg(feature = "stats")]
            dse_cost_measure_max: 0.0,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: 0,
            dual_cycle_breaks: 0,
            primal_cycle_breaks: 0,
            primal_stall_perturbations: 0,
            #[cfg(feature = "stats")]
            degenerate_dual_pivots: 0,
            #[cfg(feature = "stats")]
            zero_primal_step_pivots: 0,
            #[cfg(feature = "stats")]
            recompute_wrongsign_buckets: [0; 4],
            #[cfg(feature = "stats")]
            recompute_wrongsign_max: 0.0,
            #[cfg(feature = "stats")]
            first_recompute_flips: 0,
            #[cfg(feature = "stats")]
            first_recompute_iters: 0,
            bound_flips: 0,
            bound_flip_steps: 0,
            bound_flip_phase1_fell_back: false,
            bound_flip_handoff_iters: 0,
            pace_check_trip_iter: 0,
            phase1_coldstart_flippable: 0,
            phase1_coldstart_shiftable: 0,
            phase1_routed_costshift: false,
            max_stall_since_commit: 0,
            phase1_stall_abandons: 0,
            phase1_abandoned_wall_secs: 0.0,
            phase1_abandoned_iters: 0,
            farkas_ray: None,
            phases: PhaseBreakdown::default(),
            // No-rows shortcut never builds a basis or runs DSE (HOOK 2).
            dse_weights: None,
            basic_vars: Vec::new(),
            var_status,
            crash_seated: self.core.crash_seated, // non-vacuity counter (0 unless the crash ran)
            crash_abandoned: self.core.crash_abandoned, // abandon observable
            phase1_dual_handoff: self.core.phase1_dual_handoff,
            warm_restart_abandoned: self.core.warm_restart_abandoned,
            node_shape_route: NodeShapeRoute::Off, // inc2: solve()/CLI overrides after routing
            scaling_applied: false,                // solve_scaled stamps it when the scaler fires
            rescaled_after_row_check: false,
            row_duals: Vec::new(),
            dualized: false,
            adaptive_dse_batch: None, // the erased entry overrides after predicting
            adaptive_refactor_clock: None, // likewise
            slipstream_by_size: None, // inc6: likewise
            adaptive_compound: None,  // likewise
            adaptive_dualize: None,
            adaptive_ft_chain: None, // likewise
            ipm: None,
            composition: self.composition(),
        }
    }

    fn unbounded(&self, x: Vec<f64>) -> Solution {
        Solution {
            status: Status::Unbounded,
            stop_reason: StopReason::Concluded,
            stopped_by: None,
            objective: f64::NAN,
            x,
            iters: self.core.iters,
            work: self.core.work_done(),
            residual_refactorizes: self.core.residual_refactorizes,
            drift_refactorizes: self.core.drift_refactorizes,
            work_clock_refactorizes: self.core.basis_fact.work_clock_refactorizes(),
            amortized_clock_refactorizes: self.core.basis_fact.amortized_clock_refactorizes(),
            pivot_threshold_escalations: self.core.pivot_threshold_escalations,
            eta_budget_refactorizes: self.core.eta_budget_refactorizes,
            refactorizes: self.core.refactorizes,
            lu_fill_peak: self.core.lu_fill_peak,
            lu_fill_first: self.core.lu_fill_first,
            lu_fill_sum: self.core.lu_fill_sum,
            xb_resyncs: self.core.xb_resyncs,
            xb_adaptive_skips: self.core.xb_adaptive_skips,
            #[cfg(feature = "stats")]
            xb_lc_drift_max: self.core.xb_lc_drift_max,
            #[cfg(feature = "stats")]
            xb_lc_drift_buckets: self.core.xb_lc_drift_buckets,
            #[cfg(feature = "stats")]
            xb_pp_drift_max: self.core.xb_pp_drift_max,
            #[cfg(feature = "stats")]
            xb_pp_drift_buckets: self.core.xb_pp_drift_buckets,
            xfold_sparse_folds: self.core.xb_sparse_folds,
            xb_periodic_resyncs: self.core.xb_periodic_resyncs,
            xb_periodic_skips: self.core.xb_periodic_skips,
            singular_repairs: self.core.singular_repairs,
            other_refactorizes: self.core.other_refactorizes,
            col_ftran_sparse_routes: self.core.basis_fact.sparse_col_ftran_count(),
            col_obs_feeds: self.core.basis_fact.col_obs_feed_count(),
            adj_guard_relaxed_patches: self.core.basis_fact.adj_guard_relaxed_count(),
            append_updates: self.core.basis_fact.append_update_count(),
            packed_updates: self.core.basis_fact.packed_update_count(),
            anchor_updates: self.core.basis_fact.anchor_update_count(),
            shift_elim_updates: self.core.basis_fact.shift_elim_update_count(),
            shift_elim_entries: self.core.basis_fact.shift_elim_entry_count(),
            chuzr_set_scans: self.dual.chuzr_set_scans,
            chuzr_maintained_scans: self.dual.chuzr_maintained_scans,
            chuzr_list_scans: self.dual.chuzr_list_scans,
            chuzr_list_rebuilds: self.dual.chuzr_list_rebuilds,
            chuzr_list_refreshes: self.dual.chuzr_list_refreshes,
            chuzr_list_cutoff_rebuilds: self.dual.chuzr_list_cutoff_rebuilds,
            chuzr_taboo_rescans: self.dual.chuzr_taboo_rescans,
            dse_rechooses: self.dual.dse_rechooses,
            dse_recomputes: self.dual.dse_recomputes,
            dse_batched_recomputes: self.dual.dse_batched_recomputes,
            dse_refactor_sweeps: self.dual.dse_refactor_sweeps,
            dse_exact_writes: self.dual.dse_exact_writes,
            price_accumulate_projections: self.core.price_accumulate_projections,
            perturb_bound_flip_applied: self.dual.perturb_bound_flip_applied,
            perturb_before_phase1_applied: self.dual.perturb_before_phase1_applied,
            perturb_warm_entry_applied: self.dual.perturb_warm_entry_applied,
            perturb_warm_entry_declined: self.dual.perturb_warm_entry_declined,
            perturb_basic_applied: self.dual.perturb_basic_applied,
            perturb_nonbasic_applied: self.dual.perturb_nonbasic_applied,
            crossing_cap_clamps: self.dual.crossing_cap_clamps.get(),
            bfrt_g1_absorb_skips: self.dual.bfrt_g1_absorb_skips.get(),
            crossing_cap_wide_ties: self.dual.crossing_cap_wide_ties.get(),
            absorbed_crossings: self.dual.absorbed_crossings,
            absorb_sparse_candidate_walks: self.dual.absorb_sparse_candidate_walks,
            absorb_standing_walks: self.dual.absorb_standing_walks,
            absorb_armed_at: self.dual.absorb_armed_at,
            absorb_once_deferred: self.dual.absorb_once_deferred,
            absorb_bounded_deferred: self.dual.absorb_bounded_deferred,
            reopt_pricer: None,
            reopt_form: None,
            primal_pair_flips: self.primal.pair_flips,
            primal_rhs_perturbed: self.primal.rhs_perturbed,
            reopt_race: None,
            reopt_race_work: None,
            reopt_budget_abort: None,
            reopt_root_restart: None,
            reopt_tau_abort: None,
            dual_entering_cost_shifts: self.dual.entering_cost_shifts,
            dual_recompute_flips: self.dual.recompute_dual_flips,
            dual_recompute_shifts: self.dual.recompute_dual_shifts,
            dual_recompute_perturbations: self.dual.recompute_perturbations,
            dual_small_pivot_rejects: self.dual.small_pivot_rejects.get(),
            dual_unresolved_pivot_rejects: self.dual.unresolved_pivot_rejects,
            dual_small_pivot_relaxed: self.dual.small_pivot_relaxed.get(),
            hyper_cancels: self.core.basis_fact.hyper_cancels(),
            hyper_triangle_dense_legs: self.core.basis_fact.hyper_triangle_dense_legs(),
            solve_mark_walk_emits: self.core.basis_fact.solve_mark_walk_emits(),
            invert_single_pass_inverts: self.core.basis_fact.invert_single_pass_inverts(),
            dense_solve_lean_solves: self.core.basis_fact.dense_solve_lean_solves(),
            dense_solve_seeded_solves: self.core.basis_fact.dense_solve_seeded_solves(),
            dual_strip_rounds: self.dual.strip_rounds,
            dual_strip_flips: self.dual.strip_flips,
            exact_cleanup_pivots: self.dual.exact_cleanup_pivots,
            dual_choices_dropped_after_repair: self.dual.stale_after_repair,
            dual_strip_reshifts: self.dual.strip_reshifts,
            dual_phase1_stale_entries: self.dual.phase1_stale_entries,
            dual_phase1_strip_recomputes: self.dual.phase1_strip_recomputes,
            devex_iters: self.dual.devex_iters,
            devex_resets: self.dual.devex_resets,
            dse_abandoned: self.dual.dse_abandoned,
            dse_abandon_iter: self.dual.dse_abandon_iter,
            positive_edge_overrides: self.dual.positive_edge_overrides,
            dual_bland_picks: self.dual.bland_picks,
            dual_ordinary_picks: self.dual.ordinary_picks,
            #[cfg(feature = "stats")]
            validation_btran_count: self.dual.validation_btran_count,
            #[cfg(feature = "stats")]
            bfrt_bp_total: self.dual.bfrt_bp_total.get(),
            #[cfg(feature = "stats")]
            bfrt_bp_consumed: self.dual.bfrt_bp_consumed.get(),
            #[cfg(feature = "stats")]
            bfrt_calls: self.dual.bfrt_calls.get(),
            #[cfg(feature = "stats")]
            bfrt_bp_fixed: self.dual.bfrt_bp_fixed.get(),
            #[cfg(feature = "stats")]
            bfrt_bp_fixed_logical: self.dual.bfrt_bp_fixed_logical.get(),
            #[cfg(feature = "stats")]
            bfrt_fixed_won_logical: self.dual.bfrt_fixed_won_logical.get(),
            #[cfg(feature = "stats")]
            bfrt_scanned_total: self.dual.bfrt_scanned_total.get(),
            #[cfg(feature = "stats")]
            bfrt_scanned_fixed: self.dual.bfrt_scanned_fixed.get(),
            #[cfg(feature = "stats")]
            bfrt_fixed_won: self.dual.bfrt_fixed_won.get(),
            #[cfg(feature = "stats")]
            bfrt_g1_nonboxed: self.dual.bfrt_g1_nonboxed.get(),
            #[cfg(feature = "stats")]
            bfrt_g1_absorb: self.dual.bfrt_g1_absorb.get(),
            #[cfg(feature = "stats")]
            bfrt_multi_group: self.dual.bfrt_multi_group.get(),
            #[cfg(feature = "stats")]
            validation_btran_support_sum: self.dual.validation_btran_support_sum,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: self.dual.validation_btran_sparse_routable,
            #[cfg(feature = "stats")]
            validation_btran_routed_sparse: self.dual.validation_btran_routed_sparse,
            #[cfg(feature = "stats")]
            dse_cost_tau_density: self.dual.dse_cost_tau_density,
            #[cfg(feature = "stats")]
            dse_cost_ep_density: self.dual.dse_cost_ep_density,
            #[cfg(feature = "stats")]
            dse_cost_aq_density: self.dual.dse_cost_aq_density,
            #[cfg(feature = "stats")]
            dse_cost_ap_density: self.dual.dse_cost_ap_density,
            #[cfg(feature = "stats")]
            dse_cost_costly_iters: self.dual.dse_cost_costly_iters,
            #[cfg(feature = "stats")]
            dse_cost_eval_iters: self.dual.dse_cost_eval_iters,
            #[cfg(feature = "stats")]
            dse_cost_measure_max: self.dual.dse_cost_measure_max,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: self.dual.chuzr_sweep_calls,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: self.dual.chuzr_sweep_nanos,
            dual_cycle_breaks: self.dual.dual_cycle_breaks,
            primal_cycle_breaks: self.primal.cycle_breaks,
            primal_stall_perturbations: self.primal.stall_perturbations,
            #[cfg(feature = "stats")]
            degenerate_dual_pivots: self.dual.degenerate_dual_pivots,
            #[cfg(feature = "stats")]
            zero_primal_step_pivots: self.dual.zero_primal_step_pivots,
            #[cfg(feature = "stats")]
            recompute_wrongsign_buckets: self.dual.recompute_wrongsign_buckets,
            #[cfg(feature = "stats")]
            recompute_wrongsign_max: self.dual.recompute_wrongsign_max,
            #[cfg(feature = "stats")]
            first_recompute_flips: self.dual.first_recompute_flips,
            #[cfg(feature = "stats")]
            first_recompute_iters: self.dual.first_recompute_iters,
            bound_flips: self.dual.bound_flips,
            bound_flip_steps: self.dual.bound_flip_steps,
            bound_flip_phase1_fell_back: self.dual.bound_flip_phase1_fell_back,
            bound_flip_handoff_iters: self.dual.bound_flip_handoff_iters,
            pace_check_trip_iter: self.dual.pace_check_trip_iter,
            phase1_coldstart_flippable: self.dual.phase1_coldstart_flippable,
            phase1_coldstart_shiftable: self.dual.phase1_coldstart_shiftable,
            phase1_routed_costshift: self.dual.phase1_routed_costshift,
            max_stall_since_commit: self.core.max_stall_since_commit,
            phase1_stall_abandons: self.dual.phase1_stall_abandons,
            phase1_abandoned_wall_secs: self.dual.phase1_abandoned_wall_secs,
            phase1_abandoned_iters: self.dual.phase1_abandoned_iters,
            farkas_ray: None,
            phases: self.core.phases,
            // HOOK 2: this early-unbounded path never runs DSE; expose the basis it had.
            dse_weights: None,
            basic_vars: self.core.basis.clone(),
            // unbounded was detected mid-scan of the no-rows shortcut — no meaningful
            // per-variable statement exists (statuses were never assigned). Empty, like a
            // presolve-proven conclusion.
            var_status: Vec::new(),
            crash_seated: self.core.crash_seated, // non-vacuity counter (0 unless the crash ran)
            crash_abandoned: self.core.crash_abandoned, // abandon observable
            phase1_dual_handoff: self.core.phase1_dual_handoff,
            warm_restart_abandoned: self.core.warm_restart_abandoned,
            node_shape_route: NodeShapeRoute::Off, // inc2: solve()/CLI overrides after routing
            scaling_applied: false,                // solve_scaled stamps it when the scaler fires
            rescaled_after_row_check: false,
            row_duals: Vec::new(),
            dualized: false,
            adaptive_dse_batch: None, // the erased entry overrides after predicting
            adaptive_refactor_clock: None, // likewise
            slipstream_by_size: None, // inc6: likewise
            adaptive_compound: None,  // likewise
            adaptive_dualize: None,
            adaptive_ft_chain: None, // likewise
            ipm: None,
            composition: self.composition(),
        }
    }
    /// **abandon-to-all-slack.** Discard a singular donated basis — a crash's, or a warm
    /// restore's parent basis — and restart from the all-logical (all-slack) basis, the trivial
    /// start every cold solve uses, then factorize it (`B = −I`, never singular). The subsequent
    /// solve reaches the same optimum in bounded time, paying none of the O(m³) exact repair. A
    /// clean full reset (not a mid-construction abandon): every logical becomes basic in its own
    /// row, every structural nonbasic at a bound.
    pub(super) fn abandon_to_all_logical(&mut self) {
        let n = self.core.n;
        let m = self.core.m;
        for i in 0..m {
            self.core.basis[i] = n + i;
            self.core.status[n + i] = VarStatus::Basic;
        }
        for s in &mut self.core.status[..n] {
            *s = VarStatus::Nonbasic(NonbasicAt::Lower);
        }
        // Seat the nonbasics at their preferred bounds, then factorize the never-singular B = −I.
        self.core.init_nonbasic_at_bounds();
        self.refactorize_basis();
        debug_assert!(
            !self.core.singular_basis,
            ": the all-logical basis B = −I is never singular"
        );
    }

    /// Rebuild the basis factorization from the current `basis[i]` columns of `[A | −I]`. Used at
    /// startup and whenever the factorization asks to refactorize (eta budget / accuracy) or an
    /// update reports a singular pivot.
    pub(super) fn refactorize_basis(&mut self) {
        // the progress hook's periodic report, taken on the state the factorization is about to
        // be rebuilt from.
        self.progress_refactorization();
        let view = BasisView {
            cols: &self.core.col_csc,
            basis: &self.core.basis,
        };
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        let fac_t0 = std::time::Instant::now();
        let ok = self.core.basis_fact.refactorize(&view);
        self.core.lu_valid = ok;
        if ok && let Some(pricer) = self.dual.pricer.as_mut() {
            pricer.refactorized();
        }
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        {
            // LANE-2: direct per-rebuild wall of the from-scratch LU factorize. samply
            // under-attributes it (scatter across build kernels); this is the only honest per-rebuild
            // sizing. Records every trigger (startup, residual, eta-budget, singular) — the true total.
            let dt = fac_t0.elapsed().as_nanos() as u64;
            self.core.factorize_nanos += dt;
            self.core.factorize_samples.push(dt);
        }
        if !ok {
            // startup no-repair guard: when a startup factorize of a *donated* basis — the
            // crash's, or a warm restore's parent basis — finds it singular, do NOT pay the
            // rank-completion repair: its `dependent_pivots` exact elimination is O(m³), bounded
            // only by the solve's deadline (seymour: 97 s; a 20k-row warm node: the entire time
            // cap at zero iterations). A donated basis that does not factor has already lost the
            // bet, so the repair is sunk cost; signal singular and let the caller abandon to the
            // all-logical start. Only those two startups set this flag, so every other
            // refactorize (residual/eta/mid-solve) keeps the repair path byte-identically.
            if self.core.startup_no_repair {
                self.core.singular_basis = true;
                return;
            }
            // Mid-solve singular basis: a rank-deficient basis the LU cannot factor. The
            // **exact-retry** lives *inside* `refactorize` (a capped-Markowitz false singular
            // already retried with exact search), so reaching here means the basis is singular under
            // **exact** factorization too. **basis repair**: rather than abort, complete the rank
            // by substituting the logical `−eᵣ` for each dependent basic column and re-factorize. If
            // the repair succeeds the solve continues from a full-rank basis (a different, valid
            // vertex); only a genuinely unrepairable singular sets `singular_basis` and stops the
            // loops (they check it at their top and exit with `IterationLimit`).
            #[cfg(feature = "iter-profile")]
            eprintln!(
                "singular.basis iter={} refactorizes={} — entering the repair",
                self.core.iters, self.core.refactorizes
            );
            if !self.repair_singular_basis() {
                self.core.singular_basis = true;
                return;
            }
            // Repaired: the nonbasic structurals we evicted moved to their bounds, so the basic
            // values are stale — restore `A x − I s = 0` against the new (full-rank) factors before
            // the common post-refactorize bookkeeping below.
            self.core.singular_repairs += 1;
            self.core.recompute_basic_values();
        }
        // Single choke point for every from-scratch factorization (startup, residual-drift, and
        // eta-budget / singular-update), so this is the true total regardless of trigger.
        self.core.refactorizes += 1;
        // LU-fill characterization: sample the fresh base-factor nnz here — the one place
        // every from-scratch factor passes — and track its peak + running total. Read-only; the
        // shipped path is byte-for-byte unchanged.
        let fill = self.core.basis_fact.base_lu_nnz() as u64;
        self.core.lu_fill_peak = self.core.lu_fill_peak.max(fill);
        if self.core.lu_fill_first == 0 {
            // the FIRST factor's fill, snapshotted once. Arm-invariant (it precedes any
            // clock decision), so the refactor-clock router may read it as a feature.
            self.core.lu_fill_first = fill;
        }
        self.core.lu_fill_sum += fill;
        // A fresh factor is the natural point to discard accumulated ratio-test tolerance drift: any
        // EXPAND working tolerance built up against the old factor no longer applies (no-op otherwise).
        self.primal.ratio.reset();
        // DSE weights. A refactorize rebuilds the factorization of the *same* basis `B`, so the absolute
        // norms `wᵢ = ‖B⁻ᵀeᵢ‖²` are mathematically unchanged. By default (lazy write-back only) the
        // weights are left untouched — the per-iteration CHUZR write-back-on-select is the whole drift
        // control. But under the **smart guard** ([`DseConfig::smart_refresh`]) this is layer 3
        // of HiGHS's weight-accuracy schedule: a from-scratch factor is the cheapest point to refresh the
        // *whole* vector to exact (the fresh factors make each `eᵢ`-BTRAN accurate, and the rebuild
        // already paid the from-scratch cost), discarding the Forrest–Goldfarb round-off the recurrence
        // has accumulated. The per-pivot divergence/periodic layers (1,2) live in the dual loop; this is
        // the refactorize layer. `last_dse_recompute_iter` is reset so the periodic floor counts from here.
        // sustain: no exact recompute at refactorize — the sustained recurrence (with the
        // sweep never skipped, see the dual loop) is trusted across rebuilds; the divergence
        // trigger in the dual loop remains the only reset.
        //
        // const-gated, because `dse_weight` being non-empty no longer implies steepest-edge —
        // Devex owns a weight vector too. Without the const the counters below would bump on every
        // Devex refactorize while `recompute_dse_weights` did nothing, reporting `m`-BTRAN passes
        // that never ran. That is the exact number a DSE-abandonment switch is measured on, so a
        // diagnostics-only lie here would corrupt the decision it feeds.
        //
        // `dse_abandoned` exits for the same reason the const does — after the switch the
        // vector holds Devex reference weights, and an exact `‖B⁻ᵀeᵢ‖²` pass over them would both
        // waste `m` BTRANs and quietly restore the pricer the switch just left.
        if self.dual.caps.steepest_edge
            && !self.dual.dse_abandoned
            && self.core.opts.dual.dse.smart_refresh
            && !self.dual.dse_sustain_active
            && !self.dual.dse_weight.is_empty()
        {
            #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
            let rc_t0 = std::time::Instant::now();
            let batched = self.recompute_dse_weights();
            #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
            {
                let dt = rc_t0.elapsed().as_nanos() as u64;
                self.dual.dse_recompute_nanos += dt;
                #[cfg(feature = "ftran-profile")]
                self.dual.dse_recompute_samples.push(dt);
            }
            self.dual.dse_recomputes += 1;
            self.dual.dse_batched_recomputes += u64::from(batched);
            self.dual.last_dse_recompute_iter = self.core.iters;
        }
        // safeguard: the basic values / reduced costs are now exact (no eta-chain drift), so the
        // dual no-entering branch may assess infeasibility against them. Cleared again by the first
        // pivot (`dual_phase2`). Any stale taboos belong to a different (now-replaced) factorization.
        self.dual.dual_fresh_factors = true;
        self.dual
            .dual_taboo_rows
            .iter_mut()
            .for_each(|t| *t = false);
        // visited-basis taboo: the eta chain that produced the visited bases is gone, so the
        // visited set is wiped, the same point HiGHS clears its own on refactorize, bounding its size. A plain
        // refactorize keeps the same basis *set* (only the factor is rebuilt), but a singular
        // repair above *does* substitute logicals — either way `rehash_basis` re-derives the hash from
        // the (possibly repaired) `self.core.basis`, keeping it trivially in lock-step and absorbing both the
        // repair and the cycle-break's own forced refactorize. The cycle-taboo mask (`dual_cycle_taboo`)
        // is **not** touched here: the cycle break sets it *after* this call so it survives the forced
        // refactorize and masks the next CHUZR.
        if !self.dual.dual_visited_bases.is_empty() {
            self.dual.dual_visited_bases.clear();
        }
        self.rehash_basis();
        // maintained reduced costs were accumulated through the now-discarded eta chain;
        // recompute them fresh against the new factors (done lazily at the dual loop's top, so
        // primal-driver refactorizes pay nothing here).
        self.dual.dual_d_valid = false;
        // ρ = B⁻ᵀe_p was solved against the factors just discarded, so it is no longer the
        // pivotal row of B⁻¹ — the same staleness `dual_d_valid` records one line above. Drop the
        // handshake's tag so the update takes the plain `update` path rather than handing a
        // stale row to `update_with_pivot_row`. The carry ignores ρ, so this is invisible in a
        // release build; the append scheme CONSUMES it as the PF eta, where a stale row is a
        // correctness defect and not merely a tripped debug assertion.
        self.core.rho_row = None;
        // positive-edge jump-detection: B⁻¹ changed wholesale, so the compatibility partition (a
        // B⁻¹·aggregate FTRAN) is stale — force a rebuild on the next dual-loop iteration (which first
        // recomputes the reduced costs the rebuild's degenerate set needs). `iters` ≤ next ⇒ "rebuild
        // now"; no-op off the armed dual path.
        self.dual.positive_edge_next_refresh = self.core.iters;
    }

    /// Recompute [`dual_basis_hash`](DualSimplex::dual_basis_hash) from scratch as the XOR of every
    /// basic column's [`column_hash`]. The incremental per-pivot `^=` keeps the hash current cheaply;
    /// this O(m) rebuild re-establishes the `hash == XOR over basis` invariant at the points where the
    /// basis is (re)established wholesale — dual-loop entry and every from-scratch refactorize — so the
    /// incremental path can never drift the hash away from `self.core.basis`. Cheap and dual-only (off the
    /// dual path `dual_cycle_taboo` is empty and the visited set is never consulted, so the hash is dead
    /// state, but the rebuild is a handful of XORs and not worth gating).
    pub(super) fn rehash_basis(&mut self) {
        let mut h = 0u64;
        for &b in &self.core.basis {
            h ^= column_hash(b);
        }
        self.dual.dual_basis_hash = h;
    }

    /// **basis repair — rank-completion with logicals.** Called when a from-scratch refactorize
    /// reports the current basis singular (under *exact* factorization, the genuine case). Restore
    /// full rank by replacing each dependent basic column with the logical (slack) `−eᵣ` of its row,
    /// then re-factorize. Returns `true` iff the repaired basis factors — leaving `self.core.basis_fact`
    /// holding that factorization, the evicted structurals parked at a bound, and the substituted
    /// logicals marked basic (the caller restores `x_B` and runs the post-refactorize bookkeeping).
    ///
    /// The dependent set comes from [`Basis::dependent_rows`], which runs the deterministic
    /// **exact** elimination and rank-completes *in one pass* — so this is a true rank-`k`
    /// completion, not the one-row-at-a-time cascade the capped re-factorize produced ("Mechanism
    /// A"). Each logical `−eᵣ` is a unit column with its only nonzero in the very row the
    /// elimination could not pivot, so substituting it is guaranteed to supply the missing pivot —
    /// provided that logical is not *already* basic (then its slack cannot be re-added and the
    /// deficiency is not this-logical-repairable: we decline and let the caller stop safely). The
    /// confirming refactorize is the proof the completion worked; if it still reports singular (a
    /// deficiency no single round of own-row logicals covers) we decline rather than loop.
    fn repair_singular_basis(&mut self) -> bool {
        let view = BasisView {
            cols: &self.core.col_csc,
            basis: &self.core.basis,
        };
        let Some(pivots) = self
            .core
            .basis_fact
            .dependent_pivots(&view, self.core.deadline)
        else {
            // the exact rank-completion repair hit the solve's resource deadline. Treat it
            // exactly like an unrepairable singular — decline, and the caller stops with
            // `IterationLimit` (the same status the normal resource-limit check produces; the Status
            // taxonomy deliberately collapses the time cap and the iteration cap into one — a distinct
            // `TimeLimit` is left as a follow-up).
            return false;
        };
        if pivots.is_empty() {
            // No dependent set (a factorization with no singularity analysis, or a false singular the
            // exact pass actually factors) — nothing to substitute. Decline; the caller stops safely.
            return false;
        }
        // A repair this solve has made before is declined. The same dependent columns in the same
        // rows mean the pivots since the last repair led back to the basis it repaired, and they
        // will again: after the dual relaxed its small-pivot floor on an infeasible node LP it
        // took a pivot of `1.5e-9`, went singular, was repaired, and took the same pivot, a repair
        // every six pivots up to the iteration cap (6,538 repairs in 100,000 pivots, three pivot
        // sets in turn). Ending as an unrepairable singular basis lets a caller that retries a
        // numerical failure solve the model from a cold start.
        if self.core.repaired_pivots.contains(&pivots) {
            return false;
        }
        for &(position, row) in &pivots {
            let logical = self.core.n + row; // the slack `−e_row` that pivots the missing row
            // The repair logical must be free to enter: if it is already basic (it already spans), the
            // deficiency is not repairable by adding it. Decline and let the caller stop safely.
            if matches!(self.core.status[logical], VarStatus::Basic) {
                return false;
            }
            // Evict the redundant structural at this basis position to a finite bound (free → 0),
            // exactly as a nonbasic is parked at the cold start, and install the logical in its place.
            let evicted = self.core.basis[position];
            let at = if self.core.lo[evicted].is_finite() {
                NonbasicAt::Lower
            } else if self.core.hi[evicted].is_finite() {
                NonbasicAt::Upper
            } else {
                NonbasicAt::Zero
            };
            self.core.status[evicted] = VarStatus::Nonbasic(at);
            self.core.x[evicted] = self.core.nonbasic_value(evicted, at);
            self.core.basis[position] = logical;
            self.core.status[logical] = VarStatus::Basic;
        }
        // Re-factorize the completed basis. `refactorize` runs the configured Markowitz search (cap8
        // retries exact on a singular), so a clean factor here confirms the rank completion.
        let view = BasisView {
            cols: &self.core.col_csc,
            basis: &self.core.basis,
        };
        if !self.core.basis_fact.refactorize(&view) {
            return false;
        }
        self.core.repaired_pivots.push(pivots);
        // The basis changed (not merely re-factored), so the row edge-norms `wᵢ = ‖B⁻ᵀeᵢ‖²` no longer
        // describe it. Reset DSE weights to unit (the exact norm of the substituted logical rows, and
        // a safe restart elsewhere); the lazy CHUZR write-back re-tightens them as the dual proceeds.
        if !self.dual.dse_weight.is_empty() {
            self.dual.dse_weight.iter_mut().for_each(|w| *w = 1.0);
            self.dual.note_weights_rewritten();
        }
        // a Devex framework describes a basis too, and this is the one place the basis moves
        // without a pivot. Clearing the reference set is the "rebuild me" request — the next Devex
        // pivot sets the framework up against the repaired basis, which is not knowable here (the
        // substitution above is still settling). `clear` keeps the capacity, so no reallocation.
        self.dual.devex_reference.clear();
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
        if self.primal.pricer.needs_pivot_row() {
            // Compute the pivot row into the reusable `alpha_buf`; take it out so the `&mut self`
            // `on_pivot` call doesn't alias it, then restore (a Vec move each way, zero-copy).
            let mut alpha = std::mem::take(&mut self.core.alpha_buf);
            self.core.compute_pivot_row(row, &mut alpha);
            // the pricer's update walks the whole row.
            self.core.charge(alpha.len());
            let info = PivotInfo {
                entering,
                leaving: Some(leaving_var),
                pivot,
                pivot_row: &alpha,
            };
            self.primal.pricer.on_pivot(&info);
            self.core.alpha_buf = alpha;
        } else {
            let info = PivotInfo {
                entering,
                leaving: Some(leaving_var),
                pivot,
                pivot_row: &[],
            };
            self.primal.pricer.on_pivot(&info);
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
        let mut gaps_fused = false;
        if t != 0.0 {
            #[cfg(feature = "iter-profile")]
            let ip_t = std::time::Instant::now();
            self.core.x[q] += dir * t;
            // slipstream member 2: ride the entering column's armed support instead of
            // scanning all m rows (the pattern). Each row's update is independent, and a row
            // off the support holds an exact 0.0 in the dense image, so skipping it changes no
            // value — see `Options::slipstream_sparse_basic_update` for the one negative-zero bit caveat. Falls back
            // to the dense fold whenever no support is armed (the dense FTRAN route).
            if self.core.opts.slipstream_sparse_basic_update && self.core.col_support_valid {
                let support = std::mem::take(&mut self.core.col_support);
                self.core.charge(support.len());
                for &iu in &support {
                    let i = iu as usize;
                    self.core.x[self.core.basis[i]] -= dir * col[i] * t;
                }
                // The list arm's maintenance rides the same support: a row off it holds an
                // exact `0.0` in the column, so its value — and its gap — did not move. The
                // dense note pass below is the sweep's and the set's; this one is `O(touched)`.
                if self.dual.chuzr_list_enabled {
                    self.chuzr_observe_column(support.len());
                    if t != 0.0 && !self.dual.chuzr_list_dense {
                        for &iu in &support {
                            self.chuzr_note_row(iu as usize);
                        }
                    }
                    // In dense mode the sweep chooses off `chuzr_viol`, which the dense note
                    // pass below keeps current; off it the notes above did the same work.
                    gaps_fused = !self.dual.chuzr_list_dense;
                }
                self.core.col_support = support;
                self.core.xb_sparse_folds += 1;
            } else if self.dual.chuzr_gap_fused {
                // the maintained sweep's fused fold: the same update, and each row's signed
                // gap re-derived in the same pass from the value just written (`basis[i]` and
                // `x[b]` are in hand; only `lo[b]`/`hi[b]` are new loads). A row the column
                // leaves untouched re-derives its unchanged gap — the same expression on the
                // same floats — so the cache stays exact without a second walk of the column.
                let feas = self.core.opts.feasibility_tol;
                // The merit-cutoff list queues every touched row inline (one mark byte, one
                // push) while it is maintaining a list; in dense mode the sweep chooses and
                // nothing is queued, so the fold costs exactly the carry's.
                let queue = self.dual.chuzr_list_enabled && !self.dual.chuzr_list_dense;
                let mut touched = 0usize;
                self.core.charge(col.len());
                for (i, &ci) in col.iter().enumerate() {
                    let b = self.core.basis.iget(i);
                    let xv = self.core.x.iget(b) - dir * ci * t;
                    self.core.x.iset(b, xv);
                    let gap = super::dual::chuzr_gap(
                        xv,
                        self.core.lo.iget(b),
                        self.core.hi.iget(b),
                        feas,
                    );
                    self.dual.chuzr_viol.iset(i, gap);
                    touched += usize::from(ci != 0.0);
                    if queue
                        && ci != 0.0
                        && self.dual.chuzr_list_mark.iget(i) & super::dual::CHUZR_DIRTY == 0
                    {
                        let mark = self.dual.chuzr_list_mark.iget(i) | super::dual::CHUZR_DIRTY;
                        self.dual.chuzr_list_mark.iset(i, mark);
                        self.dual.chuzr_dirty.push(i as u32);
                    }
                }
                if self.dual.chuzr_list_enabled {
                    // The dense route's column, counted as it was folded.
                    self.chuzr_observe_column(touched);
                }
                gaps_fused = true;
            } else {
                self.core.charge(col.len());
                for (i, &ci) in col.iter().enumerate() {
                    self.core.x[self.core.basis[i]] -= dir * ci * t;
                }
                if self.dual.chuzr_list_enabled {
                    // The dense route: the column is treated as full for the density average.
                    self.chuzr_observe_column(self.core.m);
                }
            }
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_xfold_nanos
                .set(self.dual.ip_xfold_nanos.get() + ip_t.elapsed().as_nanos() as u64);
        }
        // feed the CHUZR candidate set — the rows whose x_B just moved (the column's
        // support) plus the pivot row (its basic variable is about to change identity). Touches
        // are membership-only (superset semantics; no predicate evaluated here). A separate
        // gated pass so the disabled carry pays zero cycles in the loop above (and the fused
        // fold above has already written every gap).
        if self.dual.chuzr_viol_enabled && t != 0.0 && !gaps_fused {
            self.core.charge(col.len());
            for (i, &ci) in col.iter().enumerate() {
                if ci != 0.0 {
                    self.chuzr_note_row(i);
                }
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
                self.core.x[q] = self.core.nonbasic_value(q, new_at);
                self.core.status[q] = VarStatus::Nonbasic(new_at);
                true
            }
            Some((row, _pivot, at)) => {
                let leaving = self.core.basis[row];
                // Snap the leaving variable exactly onto its bound and mark its status.
                self.core.x[leaving] = self.core.nonbasic_value(leaving, at);
                self.core.status[leaving] = VarStatus::Nonbasic(at);
                // q enters the basis in this row.
                self.core.basis[row] = q;
                self.core.status[q] = VarStatus::Basic;
                // v3: re-derive the pivot row's cached gap AFTER the swap — its basic
                // variable (and value) just changed identity.
                if self.dual.chuzr_viol_enabled {
                    self.chuzr_note_row(row);
                }
                // Update the factorization with the product-form (eta) update around the pivot
                // (`col` is the pre-pivot FTRAN image `B⁻¹ a_q`, so `col[row]` is the pivot).
                // A singular update or a full eta file triggers a refactorize from the new basis.
                // when the dual spine's CHUZR BTRAN left `ρ = B⁻ᵀe_row` live (the seam
                // handshake), hand it through — the carry scheme ignores it; the
                // append-form FT update scheme consumes it as the PF eta. Consumed either way: ρ is never
                // valid across a pivot.
                #[cfg(feature = "iter-profile")]
                let ip_t = std::time::Instant::now();
                // `Basis::update` takes the raw entering column as `(row, value)` pairs; the
                // column store is two parallel slices. One pooled gather per pivot bridges them —
                // `nnz(a_q)` entries into a buffer that is cleared and refilled, never
                // reallocated. `update_csc` below takes the slices directly and is what the
                // sparse-LU schemes actually run; this AoS form remains for implementors that
                // have not adopted it.
                let (aq_rows, aq_vals) = self.core.col_csc.col(q);
                let updated = if self.core.rho_row == Some(row) {
                    self.core.basis_fact.update_with_pivot_row_csc(
                        row,
                        col,
                        aq_rows,
                        aq_vals,
                        &self.core.rho_buf,
                    )
                } else {
                    self.core.basis_fact.update_csc(row, col, aq_rows, aq_vals)
                };
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_ftupd_nanos
                    .set(self.dual.ip_ftupd_nanos.get() + ip_t.elapsed().as_nanos() as u64);
                self.core.rho_row = None;
                self.dual.ft_update_rejected = !updated; // sustain reads this at the sweep decision
                #[cfg(feature = "iter-profile")]
                let ip_t = std::time::Instant::now();
                // Periodic resync predicate, hoisted (clippy: no blocks in conditions): every
                // `XB_RESYNC_PERIOD` (64) pivots on a short chain. The sweep seam overrides the
                // compiled cadence; `0` disables the periodic path entirely (`is_multiple_of(0)`
                // is false for every nonzero iteration count), leaving the margin window +
                // refactorize recomputes as the only resyncs — the field-parity arm (HiGHS
                // recomputes primal values only on INVERT). Measured at its knee 2026-08-04:
                // relaxing OR tightening loses on 3 of 4 Cruise heavies — the refresh buys
                // iterations, it does not merely cost recompute wall.
                let periodic_resync_due = {
                    let period = self
                        .core
                        .opts
                        .resync_period_pivots
                        .unwrap_or(XB_RESYNC_PERIOD);
                    period != 0 && self.core.iters.is_multiple_of(period)
                };
                if !updated || self.core.basis_fact.needs_refactorize() {
                    // Eta budget hit or a singular update: count this trigger (diagnostics only),
                    // then rebuild. This is the frequency Forrest–Tomlin cuts.
                    #[cfg(feature = "iter-profile")]
                    let ptail_t = std::time::Instant::now();
                    self.core.eta_budget_refactorizes += 1;
                    self.refactorize_basis();
                    if self.core.singular_basis {
                        // Singular refactorize: `u_rows` is empty — do NOT call
                        // `recompute_basic_values` (it would FTRAN on a broken factorization).
                        // Return `true` so the pivot is recorded (the loop checks `singular_basis`
                        // at its next iteration and exits with `IterationLimit`).
                        return true;
                    }
                    self.core.recompute_basic_values();
                    // rebuild branch = refactorize + the resync it forces. Divided by
                    // `eta_budget_refactorizes` this is the per-rebuild cost the ladder needs.
                    #[cfg(feature = "iter-profile")]
                    self.dual.ip_ptail_rebuild_nanos.set(
                        self.dual.ip_ptail_rebuild_nanos.get()
                            + ptail_t.elapsed().as_nanos() as u64,
                    );
                } else if self.core.basis_fact.eta_count()
                    >= self
                        .core
                        .basis_fact
                        .eta_budget()
                        .saturating_sub(
                            self.core
                                .opts
                                .resync_margin_pivots
                                .unwrap_or(XB_RESYNC_MARGIN),
                        )
                        .max(RESIDUAL_CHECK_MIN_ETAS)
                {
                    // Long-chain resync: the incremental `x_B` update accumulates enough round-off
                    // drift in the final `XB_RESYNC_MARGIN` pivots before a forced rebuild to
                    // corrupt the ratio test into a false `Infeasible`/`Unbounded` on an
                    // ill-conditioned, budget-capped solve. Resync every pivot in that
                    // window; count it so a gate can assert the guard demonstrably fired (same
                    // pattern as `residual_refactorizes`).
                    #[cfg(feature = "iter-profile")]
                    let ptail_lc_t = std::time::Instant::now();
                    if self.core.opts.resync_margin_adaptive && self.core.xb_lc_skips_left > 0 {
                        // The adaptive cadence: the last firing showed the drift it replaced was
                        // quiet, so this opportunity is passed over. The refactorize that ends this
                        // eta chain still recomputes `x_B`, which is what bounds a skip's exposure.
                        self.core.xb_lc_skips_left -= 1;
                        self.core.xb_adaptive_skips += 1;
                    } else {
                        self.core.xb_resyncs += 1;
                        self.core.recompute_basic_values();
                        if self.core.opts.resync_margin_adaptive {
                            self.core.note_adaptive_drift();
                        }
                        // What this firing actually replaced — the census that says whether the
                        // guard is load-bearing on a given model, without waiting for drift to
                        // surface as a wrong answer. Compiles out of a default release build.
                        #[cfg(feature = "stats")]
                        self.core.record_xb_drift(true);
                    }
                    #[cfg(feature = "iter-profile")]
                    self.dual.ip_ptail_longchain_nanos.set(
                        self.dual.ip_ptail_longchain_nanos.get()
                            + ptail_lc_t.elapsed().as_nanos() as u64,
                    );
                } else if periodic_resync_due {
                    #[cfg(feature = "iter-profile")]
                    let ptail_pp_t = std::time::Instant::now();
                    if self.core.opts.resync_period_adaptive && self.core.xb_pp_skips_left > 0 {
                        // The adaptive periodic cadence: the last periodic firing showed the
                        // drift it replaced was quiet, so this period is passed over. The
                        // refactorize that ends the eta chain still recomputes `x_B`, which is
                        // what bounds a skip's exposure — exactly as for the long-chain run.
                        self.core.xb_pp_skips_left -= 1;
                        self.core.xb_periodic_skips += 1;
                    } else {
                        self.core.xb_periodic_resyncs += 1;
                        self.core.recompute_basic_values();
                        if self.core.opts.rebuild_on_drift
                            && self.core.xb_last_drift
                                > self.core.opts.feasibility_tol * XB_ADAPTIVE_QUIET_FRACTION
                        {
                            // The drift-triggered rebuild: the chain has drifted past the quiet bar
                            // (ADR 0091 (the long-chain x_B guard fires on measured drift)), so the next pivot rebuilds instead of riding the count budget
                            // to its guard.
                            self.core.basis_fact.request_refactorize();
                            self.core.drift_refactorizes += 1;
                        }
                        if self.core.opts.resync_period_adaptive {
                            self.core.note_periodic_drift();
                        }
                        #[cfg(feature = "stats")]
                        self.core.record_xb_drift(false);
                    }
                    #[cfg(feature = "iter-profile")]
                    self.dual.ip_ptail_periodic_nanos.set(
                        self.dual.ip_ptail_periodic_nanos.get()
                            + ptail_pp_t.elapsed().as_nanos() as u64,
                    );
                }
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_ptail_nanos
                    .set(self.dual.ip_ptail_nanos.get() + ip_t.elapsed().as_nanos() as u64);
                true
            }
        }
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
        if self.core.basis_fact.eta_count() < RESIDUAL_CHECK_MIN_ETAS
            || !self.core.iters.is_multiple_of(RESIDUAL_CHECK_EVERY)
        {
            return col;
        }
        // the residual: an `m`-length product over the column and a max over it.
        self.core.charge(2 * self.core.m);
        if self.core.ftran_residual(q, &col) <= REFACTOR_RESIDUAL_TOL {
            return col;
        }
        self.drift_refactorize_and_resolve(q, col)
    }

    /// **dual-simplex drift guard** — routes between the per-pivot FTRAN-residual sweep
    /// ([`refactorize_if_drifted`](Self::refactorize_if_drifted)) and a scalar alpha cross-check.
    /// The cross-check compares the pivot element computed two independent ways — `α_row =
    /// alpha[q]` from the pivot-row projection (`ρᵀa_q`, read back from `alpha_buf`) and `α_col =
    /// col[p]` from the entering FTRAN — and declares eta-chain drift when they disagree past
    /// [`NUMERICAL_TROUBLE_TOL`] (relative, multiply form; ≥1 eta since the last rebuild). Zero
    /// extra linear algebra vs the residual sweep's O(nnz B) `B·col` product per pivot. Dual-only:
    /// the primal loops FTRAN before the leaving row exists, so they call `refactorize_if_drifted`
    /// directly.
    // **dual-spine drift guard** — routes between the carry's per-pivot FTRAN-residual
    // sweep ([`refactorize_if_drifted`](Self::refactorize_if_drifted)) and the same scalar alpha
    // cross-check HiGHS runs. The cross-check compares the pivot element
    // computed two independent ways — `α_row = alpha[q]` from the pivot-row projection
    // (`ρᵀa_q`, read back from `alpha_buf`) and `α_col = col[p]` from the entering FTRAN — and
    // declares eta-chain drift when they disagree past [`NUMERICAL_TROUBLE_TOL`] (relative,
    // multiply form; ≥1 eta since the last rebuild, the same precondition HiGHS guards its own check with). Zero extra
    // linear algebra vs the residual sweep's O(nnz B) `B·col` product per pivot. Dual-only:
    // the primal loops FTRAN before the leaving row exists, so they call
    // `refactorize_if_drifted` directly.
    pub(super) fn dual_drift_guard(&mut self, p: usize, q: usize, col: Vec<f64>) -> Vec<f64> {
        if !self.core.opts.drift_check {
            return self.refactorize_if_drifted(q, col);
        }
        // A freshly rebuilt factorization is exact — a mismatch there cannot be eta drift, and
        // reinverting again would loop (the same guard HiGHS keeps).
        if self.core.basis_fact.eta_count() == 0 {
            return col;
        }
        let a_col = col[p].abs();
        let a_row = self.core.alpha_buf[q].abs();
        // The `debug.drift_alpha_tol` seam (test-only, `None` in production) lets the non-vacuity
        // gate force-fire the predicate with a negative tolerance on a tiny fixture.
        let tol = self
            .core
            .opts
            .debug
            .drift_alpha_tol
            .unwrap_or(NUMERICAL_TROUBLE_TOL);
        if (a_col - a_row).abs() <= tol * a_col.min(a_row) {
            return col;
        }
        // HiGHS's reinvert-on-numerical-trouble rule: trouble this soon after a rebuild is not eta
        // drift — the factor itself is unstable — so the next from-scratch factorization admits
        // only more conservative pivots (τ ×5, capped at 0.5). One-way within the solve; the
        // rebuild below is what puts the new τ to work.
        if self.core.opts.pivot_threshold_escalation
            && self.core.basis_fact.eta_count() < PIVOT_ESCALATION_UPDATE_WINDOW
        {
            self.core.basis_fact.escalate_pivot_threshold_hint();
            self.core.pivot_threshold_escalations += 1;
        }
        self.drift_refactorize_and_resolve(q, col)
    }

    /// The shared drift-recovery tail: count the trigger, rebuild the factorization, resync the
    /// basic values, and re-FTRAN the entering column against the fresh factors. On a singular
    /// rebuild the old column is returned — the loop exits gracefully at its next check.
    fn drift_refactorize_and_resolve(&mut self, q: usize, col: Vec<f64>) -> Vec<f64> {
        // The drift trigger fired: count it (diagnostics only) before rebuilding.
        self.core.residual_refactorizes += 1;
        self.refactorize_basis();
        if self.core.singular_basis {
            // Singular refactorize: return the old column — the loop will see
            // `singular_basis = true` at its next iteration check and exit gracefully with
            // `IterationLimit` before any further LU access on the broken factorization.
            return col;
        }
        self.core.recycle_col(col); // the re-solve below reuses the buffer
        self.core.recompute_basic_values();
        self.core.ftran_col(q)
    }
    // --- Finalization ----------------------------------------------------------------------

    /// Why this solve stopped, derived at the single `finish` chokepoint.
    ///
    /// Derived rather than threaded: there are ~22 `return Status::IterationLimit` sites across the
    /// drivers, and plumbing a reason through every one of them would be a large diff with many
    /// chances to attach the wrong label. Every condition below is already observable here — these
    /// are the same fields [`hit_resource_limit`](Solver::hit_resource_limit) consults.
    ///
    /// **Order is the semantics.** A numerical failure is checked first because it can coincide
    /// with a spent budget, and "unrepairable singular basis" is the honest answer whenever it
    /// holds — reporting the budget in that case is the very confusion this fixes.
    ///
    /// [`Unattributed`](StopReason::Unattributed) is a real outcome, not a fallback: if a solve
    /// stops with no known limit reached, that is a finding, and labelling it as a budget would
    /// hide exactly what spent time chasing.
    /// **The returned point, checked against the model**: every structural inside its
    /// box and every row activity `(Ax)_i` inside its row box, each at the engine's relative
    /// feasibility bar — the same bar the loops certify basics with, applied to the whole point
    /// instead of the loops' partial view. Read after the final resync. `O(nnz)`, once per solve.
    /// path trace (feature `iter-profile`): the primal cleanup's entry census.
    #[cfg(feature = "iter-profile")]
    fn trace_cleanup_entry(&self) {
        let y = self.core.btran(&self.core.cost.clone());
        let opt = self.core.opts.optimality_tol;
        let (mut n_abs, mut n_var, mut sum, mut max) = (0usize, 0usize, 0.0f64, 0.0f64);
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            if self.core.lo[k] == self.core.hi[k] {
                continue;
            }
            let d = self.reduced_cost(k, &self.core.cost, &y);
            let viol = match at {
                NonbasicAt::Lower => -d,
                NonbasicAt::Upper => d,
                NonbasicAt::Zero => d.abs(),
            };
            if viol > opt {
                n_abs += 1;
            }
            if viol > self.core.dual_tol[k] {
                n_var += 1;
                sum += viol;
                max = max.max(viol);
            }
        }
        let obj: f64 = self
            .core
            .cost
            .iter()
            .zip(&self.core.x)
            .map(|(c, x)| c * x)
            .sum();
        eprintln!(
            "cleanup.entry iters={} obj={obj:.10e} dinf_abs={n_abs} dinf_var={n_var} sum={sum:.4e} max={max:.4e}",
            self.core.iters
        );
    }

    fn returned_point_is_feasible(&self) -> bool {
        let n = self.core.n;
        #[cfg(feature = "iter-profile")]
        let trace = std::env::var_os("EINHEIT_ITER_TRACE").is_some();
        for j in 0..n {
            let (x, lo, hi) = (self.core.x[j], self.core.lo[j], self.core.hi[j]);
            let tol = self.bound_violation_tol(x, lo, hi);
            if !x.is_finite() || x < lo - tol || x > hi + tol {
                #[cfg(feature = "iter-profile")]
                if trace {
                    eprintln!("audit.fail col={j} x={x:.6e} lo={lo:.6e} hi={hi:.6e} tol={tol:.3e}");
                }
                return false;
            }
        }
        // Row activities from the structurals alone (`Ax`), against the row boxes the logicals
        // carry — independent of the maintained logical values, which is the point.
        //
        // Judged at the engine tolerance PLUS the rounding-error floor of the sum that produced
        // the activity: `|fl(Σ a_ij x_j) − Σ a_ij x_j| ≤ γ_k Σ |a_ij x_j|` with `γ_k ≈ k u` for a
        // `k`-term sum (Higham, *Accuracy and Stability of Numerical Algorithms*, §4.2). A
        // violation inside that floor is not observable — neither by this audit nor by the
        // refinement above, whose residual is the same sum — so a row of large cancelling terms
        // (leo1's row 0: terms of order 1e7–1e9 summing to 0, an equality at 0) would otherwise
        // be failed at 1e-7 for a `1.6e-7` that double precision cannot resolve, and the cold
        // scaled path would pass the same vertex only because it audits in scaled space (leo1:
        // every warm re-solve on the handle, and the unscaled cold solve, read
        // `InfeasiblePoint` at 0 pivots on a node the field solves). The floor is per row,
        // bounded by the row's own terms, and is zero on a row whose terms are small — a real
        // violation (dano3mip's 664 rows at 1e3) stays a real violation.
        let mut act = vec![0.0f64; self.core.m];
        let mut act_abs = vec![0.0f64; self.core.m];
        let mut terms = vec![0u32; self.core.m];
        for j in 0..n {
            let x = self.core.x[j];
            if x == 0.0 {
                continue;
            }
            let (rows, vals) = self.core.col_csc.col(j);
            for (&i, &a) in rows.iter().zip(vals) {
                let i = i as usize;
                let t = a * x;
                act[i] += t;
                act_abs[i] += t.abs();
                terms[i] += 1;
            }
        }
        for (i, &v) in act.iter().enumerate() {
            let (lo, hi) = (self.core.lo[n + i], self.core.hi[n + i]);
            // γ_k with the unit roundoff u = ε/2 (the 1/(1 − k u) factor is 1 to double precision
            // for any k a row can hold).
            let tol = self.bound_violation_tol(v, lo, hi)
                + f64::from(terms[i]) * (f64::EPSILON / 2.0) * act_abs[i];
            if !v.is_finite() || v < lo - tol || v > hi + tol {
                #[cfg(feature = "iter-profile")]
                if trace {
                    eprintln!(
                        "audit.fail row={i} act={v:.9e} lo={lo:.6e} hi={hi:.6e} tol={tol:.3e} basic_logical_x={:.9e}",
                        self.core.x[n + i]
                    );
                }
                return false;
            }
        }
        true
    }

    /// The controller named on a solve that [`StopReason::Stopped`] ended; `None` otherwise, so a
    /// stop asked for too late to end the solve is not reported.
    fn stopped_by(&self, stop_reason: StopReason) -> Option<String> {
        if stop_reason == StopReason::Stopped {
            self.core.stopped_by.clone()
        } else {
            None
        }
    }

    pub(super) fn derive_stop_reason(&self, status: Status) -> StopReason {
        if status != Status::IterationLimit {
            return StopReason::Concluded;
        }
        // A controller's stop arms the deadline, and a deadline can also end the rank-completion
        // repair as an unrepairable singular basis; the stop is what ended the solve either way.
        if self.core.stopped_by.is_some() {
            return StopReason::Stopped;
        }
        if self.core.infeasible_point {
            return StopReason::InfeasiblePoint;
        }
        if self.core.refactor_churn {
            return StopReason::RefactorChurn;
        }
        if self.core.singular_basis {
            return StopReason::SingularBasis;
        }
        // The warm child's τ-cost guard stopped the loop on purpose: a decision the handle acts
        // on, read before the caps because it is what ended the solve.
        if self.dual.reopt_tau_guard_tripped {
            return StopReason::TauCostAbort;
        }
        if self
            .core
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return StopReason::TimeLimit;
        }
        if self.core.iters >= self.core.opts.max_iters {
            return StopReason::IterationCap;
        }
        if self
            .dual
            .bound_flip_handoff_cap
            .is_some_and(|c| self.core.iters >= c)
        {
            return StopReason::EarlyAbandon;
        }
        StopReason::Unattributed
    }

    /// Package the structural solution and objective in the model's original sense.
    /// Whether the primal cleanup left an objective error worth an exact pass: the wrong-signed
    /// reduced costs below the tolerance on columns with a finite range, each times that range,
    /// add up to more than [`EXACT_CLEANUP_GAIN`] of the objective. The tolerance bounds each
    /// reduced cost, not their sum: Mészáros `delf002` ended the cost-shift path with seven such
    /// columns, the largest 8.4e-8, worth 1.8e-5 of objective, 1.4e-6 relative above its optimum.
    pub(super) fn cleanup_leaves_objective_error(&self) -> bool {
        let y = self.core.btran(&self.core.cost.clone());
        let mut gain = 0.0f64;
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
            if lo == hi || !lo.is_finite() || !hi.is_finite() {
                continue;
            }
            let d = self.reduced_cost(k, &self.core.cost, &y);
            let wrong = match at {
                NonbasicAt::Lower => -d,
                NonbasicAt::Upper => d,
                NonbasicAt::Zero => d.abs(),
            };
            if wrong > 0.0 {
                gain += wrong * (hi - lo);
            }
        }
        let objective: f64 = self
            .core
            .cost
            .iter()
            .zip(&self.core.x)
            .map(|(c, x)| c * x)
            .sum();
        gain > EXACT_CLEANUP_GAIN * objective.abs().max(1.0)
    }

    /// The exact final cleanup: the primal phase 2 once more, pricing at
    /// [`EXACT_CLEANUP_TOL_FACTOR`] of each column's tolerance, within [`EXACT_CLEANUP_PIVOTS`]
    /// pivots, then the ordinary cleanup to re-read the result at the tolerance. Primal pivots keep
    /// the point feasible and never raise the objective, so a pass the cap cuts short still leaves
    /// a point at least as good; only a caller's limit spent meanwhile ends the solve on it.
    fn exact_cleanup(&mut self) -> Status {
        let started = self.core.iters;
        let saved_cap = self.core.round_iter_cap;
        self.core.round_iter_cap = self.core.iters.saturating_add(EXACT_CLEANUP_PIVOTS);
        self.core.pricing_tol_factor = EXACT_CLEANUP_TOL_FACTOR;
        let exact = self.phase2();
        self.core.pricing_tol_factor = 1.0;
        self.core.round_iter_cap = saved_cap;
        self.dual.exact_cleanup_pivots += self.core.iters - started;
        match exact {
            Status::Optimal | Status::IterationLimit if !self.hit_resource_limit() => self.phase2(),
            other => other,
        }
    }

    pub(super) fn finish(mut self, status: Status) -> Solution {
        self.finish_solution(status)
    }

    /// [`finish`](Self::finish), and hand back the parts the next warm solve of a persistent
    /// handle takes over (`Persist`): the internal form, the factorization, the basis it left on,
    /// the point, the edge weights. The solver is consumed either way.
    pub(super) fn finish_persist(mut self, status: Status) -> (Solution, Persist) {
        let sol = self.finish_solution(status);
        (sol, self.into_persist())
    }

    /// Move the persistable parts out of a finished solver.
    pub(super) fn into_persist(self) -> Persist {
        let lu_valid = self.core.lu_valid && !self.core.singular_basis;
        Persist {
            parts: Parts {
                dual_tol: self.core.dual_tol,
                optimality_tol: self.core.opts.optimality_tol,
                row_view: self.core.row_view,
                col_csc: self.core.col_csc,
                status: self.core.status,
                basis: self.core.basis,
                x: self.core.x,
                dse_weight: self.dual.dse_weight,
                lu_valid,
                tau_density: self.dual.dse_cost_tau_density,
                absorb_armed_at: self.dual.absorb_armed_at,
                primal_pair: self.primal.pair,
                primal_weight: {
                    let mut pricer = self.primal.pricer;
                    pricer.take_weights()
                },
                primal_pse_weight: self.primal.pse_weight,
                pricer: self.dual.pricer,
            },
            basis_fact: self.core.basis_fact,
        }
    }

    fn finish_solution(&mut self, status: Status) -> Solution {
        // the running phase ends here, whichever exit the solve took.
        self.progress_phase(None);
        // τ-tax wall attribution: total nanos in the DSE `τ = B⁻¹ρ` FTRAN. Divide by the solve's
        // `stats.wall_secs` for the τ-FTRAN's fraction of wall (the prize-size the density profile can't
        // give). Printed alongside the `ftran-profile` histogram; compiles out of a default build.
        #[cfg(feature = "ftran-profile")]
        eprintln!(
            "ftran-profile: tau_ftran_nanos={}",
            self.dual.tau_ftran_nanos
        );
        #[cfg(feature = "ftran-profile")]
        eprintln!(
            "ftran-profile: validation_btran_nanos={}",
            self.dual.validation_btran_nanos
        );
        #[cfg(feature = "ftran-profile")]
        eprintln!(
            "ftran-profile: dse_recompute_nanos={}",
            self.dual.dse_recompute_nanos
        );
        // Per-recompute distribution: does the recompute cost hide a FAT TAIL (a few late/expensive
        // recomputes dominate) — the sustain "which recomputes does it drop" question.
        #[cfg(feature = "ftran-profile")]
        {
            let mut s = self.dual.dse_recompute_samples.clone();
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
                self.dual.dse_recompute_samples
            );
        }
        // LANE-2: entering-column FTRAN wall + per-op cost (÷ calls). The ~13%-of-wall
        // genuine per-pivot solve — direct-timed so it can be compared per-op to HiGHS's own per-solve FTRAN timing counter.
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        {
            let calls = self.core.entering_ftran_calls;
            let per_op = self
                .core
                .entering_ftran_nanos
                .checked_div(calls)
                .unwrap_or(0);
            eprintln!(
                "ftran-profile: entering_ftran_nanos={} calls={calls} per_op_ns={per_op}",
                self.core.entering_ftran_nanos
            );
        }
        // per-pivot decomposition: total nanos by dual phase-2 component (÷ iters = per-pivot).
        // `rt_fallback` is the empty-flip re-test inside the BFRT (also counted in calls); `tau_ftran`
        // rides the shared timer; the entering FTRAN comes from `lane2-profile`'s print. The
        // residual vs `stats.wall_secs` is the un-timed rest (refactorize, x_B resync, phase 1,
        // presolve — the CHUZR-internal BTRAN is *inside* `chuzr`).
        #[cfg(feature = "iter-profile")]
        {
            let it = self.core.iters.max(1);
            let line = |name: &str, nanos: u64| {
                eprintln!(
                    "iter-profile: {name}_nanos={nanos} per_iter_ns={}",
                    nanos / it
                );
            };
            line("chuzr", self.dual.ip_chuzr_nanos.get());
            line("chuzr_choose", self.dual.ip_chuzr_choose_nanos.get());
            line("chuzr_rebuild", self.dual.ip_chuzr_rebuild_nanos.get());
            line("chuzr_dirty", self.dual.ip_chuzr_dirty_nanos.get());
            line("chuzr_scan", self.dual.ip_chuzr_scan_nanos.get());
            line("chuzr_maint", self.dual.ip_chuzr_maint_nanos.get());
            line("chuzr_vbtran", self.dual.ip_chuzr_vbtran_nanos.get());
            eprintln!(
                "iter-profile: chuzr_rechoices={} chuzr_dirty_drained={} chuzr_list_scanned={} \
                 chuzr_rb_above={} chuzr_rb_tied={} chuzr_rb_band={}",
                self.dual.ip_chuzr_rechoices.get(),
                self.dual.ip_chuzr_dirty_drained.get(),
                self.dual.ip_chuzr_list_scanned.get(),
                self.dual.ip_chuzr_rb_above.get(),
                self.dual.ip_chuzr_rb_tied.get(),
                self.dual.ip_chuzr_rb_band.get()
            );
            line("project", self.dual.ip_project_nanos.get());
            line("tau_ftran", self.dual.tau_ftran_nanos);
            line("bfrt_collect", self.dual.ip_collect_nanos.get());
            line("bfrt_walk", self.dual.ip_walk_nanos.get());
            line("rt_fallback", self.dual.ip_rtfb_nanos.get());
            line("flip_fold", self.dual.ip_flip_nanos.get());
            line("pivot", self.dual.ip_pivot_nanos.get());
            line("pivot_xfold", self.dual.ip_xfold_nanos.get());
            line("pivot_ftupd", self.dual.ip_ftupd_nanos.get());
            line("pivot_tail", self.dual.ip_ptail_nanos.get());
            line("ptail_rebuild", self.dual.ip_ptail_rebuild_nanos.get());
            line("ptail_longchain", self.dual.ip_ptail_longchain_nanos.get());
            line("ptail_periodic", self.dual.ip_ptail_periodic_nanos.get());
            // the DSE exact-weight recompute — previously visible only under
            // `ftran-profile`, so the leg table did not close over the DSE lane.
            line("dse_recompute", self.dual.dse_recompute_nanos);
            line("upd_duals", self.dual.ip_upd_duals_nanos.get());
            eprintln!(
                "iter-profile: absorb_full_walks={} absorb_full_walk_entries={} absorb_full_walk_absorbed={} absorbed_total={}",
                self.dual.ip_absorb_full_walks.get(),
                self.dual.ip_absorb_full_walk_entries.get(),
                self.dual.ip_absorb_full_walk_absorbed.get(),
                self.dual.absorbed_crossings
            );
            line("dse_update", self.dual.ip_dse_nanos.get());
            // resync split: the three parts of `recompute_basic_values`, plus what its
            // assembly actually walked. `cols_deref / (calls * ntot)` says whether the assembly
            // dereferences the column store or merely scans past zero-valued nonbasics.
            eprintln!(
                "iter-profile: xb_asm_nanos={} xb_ftran_nanos={} xb_scatter_nanos={} \
                 xb_calls={} xb_cols_deref={} xb_nnz_touched={} ntot={}",
                self.core.xb_asm_nanos,
                self.core.xb_ftran_nanos,
                self.core.xb_scatter_nanos,
                self.core.xb_calls,
                self.core.xb_cols_deref,
                self.core.xb_nnz_touched,
                self.core.ntot,
            );
            eprintln!(
                "iter-profile: iters={} rt_fallback_calls={}",
                self.core.iters,
                self.dual.ip_rtfb_calls.get()
            );
            // the sparse DSE weight sweep's non-vacuity + prize observable. `visited` vs
            // `scanned` is rows actually touched vs rows the carry's `0..m` scan would touch, so
            // `1 - visited/scanned` is the dead fraction this seam removes. Zero hits under the
            // carry, by construction.
            // block decomposition: which arm each of the two routed kernels took, and the
            // dense projection's dead-load fraction. `proj_dense_visited` is the sweep's trip
            // count and `proj_dense_multiplied` the products that survived the `ρ != 0` guard, so
            // `1 - multiplied/visited` is the share a supp(ρ)-driven form would never touch.
            eprintln!(
                "iter-profile: proj_sparse_arm={} proj_dense_arm={} proj_rho_supp_sum={} \
                 proj_alpha_nnz_sum={} proj_alpha_ntot_sum={} proj_alpha_sparse_calls={} \
                 proj_dense_visited={} proj_dense_multiplied={} collect_sparse_arm={} \
                 collect_dense_arm={} collect_visited={}",
                self.core.proj_sparse_arm,
                self.core.proj_dense_arm,
                self.core.proj_rho_supp_sum,
                self.core.proj_alpha_nnz_sum,
                self.core.proj_alpha_ntot_sum,
                self.core.proj_alpha_sparse_calls,
                self.core.proj_dense_visited,
                self.core.proj_dense_multiplied,
                self.dual.collect_sparse_arm.get(),
                self.dual.collect_dense_arm.get(),
                self.dual.collect_visited.get(),
            );
            // grind attribution: where the bound-flip phase 1 spends its wall. On a solve that
            // ABANDONS these sum to `phase1_abandoned_wall_secs`; the residual against it is the
            // unattributed remainder, and a residual over 10% voids the share reading.
            eprintln!(
                "iter-profile: p1bf_setup_nanos={} p1bf_correct_nanos={} \
                 p1bf_recompute_nanos={} p1bf_phase2_nanos={} p1bf_count_nanos={} \
                 p1bf_restore_nanos={} p1bf_rounds={} p1bf_flips={}",
                self.dual.p1bf_setup_nanos.get(),
                self.dual.p1bf_correct_nanos.get(),
                self.dual.p1bf_recompute_nanos.get(),
                self.dual.p1bf_phase2_nanos.get(),
                self.dual.p1bf_count_nanos.get(),
                self.dual.p1bf_restore_nanos.get(),
                self.dual.p1bf_rounds.get(),
                self.dual.p1bf_flips.get(),
            );
            eprintln!(
                "iter-profile: p1sw_entry_infeas={} p1sw_entry_infeas_max={:.6e}",
                self.dual.p1sw_entry_infeas.get(),
                self.dual.p1sw_entry_infeas_max.get(),
            );
            eprintln!(
                "iter-profile: dse_sweep_sparse_hits={} dse_sweep_visited={} \
                 dse_sweep_scanned={}",
                self.dual.dse_sweep_sparse_hits,
                self.dual.dse_sweep_visited,
                self.dual.dse_sweep_scanned
            );
            // The BFRT flip-step policy probe: our flip-step count against the HiGHS-band
            // counterfactual replayed on the same breakpoints (see `ip_hb_calls`' field docs).
            eprintln!(
                "iter-profile: bfrt_walks={} bfrt_ours_flipped={} bfrt_hb_g0_stop={} \
                 bfrt_hb_g0_nonboxed={} bfrt_flip_hb_stop={} bfrt_g0_ours_sum={} \
                 bfrt_g0_hb_sum={} bfrt_groups_flipped={} bfrt_degen_flips={} \
                 bfrt_flip_ftrans={} bfrt_flip_rows={}",
                self.dual.ip_hb_calls.get(),
                self.dual.ip_ours_flipped.get(),
                self.dual.ip_hb_g0_stop.get(),
                self.dual.ip_hb_g0_nonboxed.get(),
                self.dual.ip_flip_hb_stop.get(),
                self.dual.ip_g0_ours_sum.get(),
                self.dual.ip_g0_hb_sum.get(),
                self.dual.ip_groups_flipped.get(),
                self.dual.ip_degen_flips.get(),
                self.dual.ip_flip_ftrans.get(),
                self.dual.ip_flip_rows.get(),
            );
            // The BFRT's reach: how many of the columns the simplex was handed are FLIPPABLE
            // (`boxed_flip_side`'s predicate — both bounds finite and distinct). This is the model
            // shape the ratio test operates on, so a flip-step count is only comparable across
            // solvers at a comparable boxed share.
            let boxed = (0..self.core.ntot)
                .filter(|&k| {
                    let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
                    lo.is_finite() && hi.is_finite() && lo < hi
                })
                .count();
            eprintln!(
                "iter-profile: model_ntot={} model_rows={} model_boxed={boxed}",
                self.core.ntot, self.core.m
            );
        }
        // col_aq-class probe: how often was the always-dense entering-column FTRAN's result
        // hyper-sparse enough (`< K_HYPER_FTRAN`) for the reachability path the router never
        // offered it? Sizes the per-class routing lever (the same per-class density estimate HiGHS keeps).
        #[cfg(feature = "ftran-profile")]
        {
            let total: u64 = self.core.col_ftran_result_hist.iter().sum();
            let below = self.core.col_ftran_below_k;
            let frac = if total == 0 {
                0.0
            } else {
                below as f64 / total as f64
            };
            let mean_nnz = self
                .core
                .col_ftran_input_nnz
                .checked_div(total)
                .unwrap_or(0);
            eprintln!(
                "ftran-profile: col_class total={total} below_k={below} frac={frac:.3} \
                 input_nnz_mean={mean_nnz} m={}",
                self.core.m
            );
            eprintln!(
                "ftran-profile: col_class_hist={:?}",
                self.core.col_ftran_result_hist
            );
            eprintln!("ftran-profile: col_class_seq={:?}", self.core.col_ftran_seq);
        }
        // LANE-2: from-scratch LU factorize wall + per-rebuild cost + distribution. The
        // ~21%-of-wall fresh bucket — direct-timed so the per-rebuild cost can be compared to HiGHS
        // `INVERT`. `factorize_samples.len()` is the true rebuild count (== `refactorizes`).
        #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
        {
            let mut s = self.core.factorize_samples.clone();
            s.sort_unstable();
            let n = s.len();
            let pct = |p: f64| -> u64 {
                if n == 0 {
                    0
                } else {
                    s[(((n as f64 - 1.0) * p).round() as usize).min(n - 1)]
                }
            };
            let per_rebuild = self.core.factorize_nanos.checked_div(n as u64).unwrap_or(0);
            eprintln!(
                "ftran-profile: factorize_nanos={} rebuilds={n} per_rebuild_ns={per_rebuild} \
                 min={} p50={} p90={} p99={} max={}",
                self.core.factorize_nanos,
                s.first().copied().unwrap_or(0),
                pct(0.50),
                pct(0.90),
                pct(0.99),
                s.last().copied().unwrap_or(0),
            );
            eprintln!(
                "ftran-profile: factorize_seq_ns={:?}",
                self.core.factorize_samples
            );
        }
        // HOOK 2: the DSE weights (row-indexed ‖B⁻ᵀeᵢ‖²) the dual maintained, `Some` only under
        // dual + steepest (`dse_weight` is empty otherwise), and the final basis. Diagnostics only.
        let dse_weights = if self.dual.dse_weight.is_empty() {
            None
        } else {
            Some(self.dual.dse_weight.clone())
        };
        let basic_vars = self.core.basis.clone();
        // surface 3: the complete per-variable status — the warm-start state (`basic_vars`
        // alone loses which bound each nonbasic boxed variable sits at). One O(ntot) map at
        // termination, never per-iteration.
        let var_status: Vec<crate::lp::solution::BasisStatus> = self
            .core
            .status
            .iter()
            .map(|s| match s {
                VarStatus::Basic => crate::lp::solution::BasisStatus::Basic,
                VarStatus::Nonbasic(NonbasicAt::Lower) => {
                    crate::lp::solution::BasisStatus::NonbasicLower
                }
                VarStatus::Nonbasic(NonbasicAt::Upper) => {
                    crate::lp::solution::BasisStatus::NonbasicUpper
                }
                VarStatus::Nonbasic(NonbasicAt::Zero) => {
                    crate::lp::solution::BasisStatus::NonbasicFree
                }
            })
            .collect();
        // surface-3 consistency: `var_status` (the flat per-variable statement) and
        // `basic_vars` (the ordered row→variable map) are two views of one basis and must agree —
        // exactly `basic_vars.len()` variables carry `Basic`, and every variable named in
        // `basic_vars` is one of them. Debug-only: a divergence here is an export desync that would
        // corrupt a warm-start restore, not a benign numerical drift.
        #[cfg(debug_assertions)]
        {
            use crate::lp::solution::BasisStatus;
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
        // The final feasibility audit. A loop's `Optimal` is a claim about its OWN view of
        // the point (the basic values it maintained, against the boxes it holds); the point it
        // hands back is a fact. Resync once and check every column and every row of the model at
        // the engine tolerance; a violation means a numerical failure the loops did not see
        // (dano3mip: the dual carry declared `Optimal 289.57` on a point violating 664 rows —
        // repairs had moved the vertex under the primal cleanup), and the honest status for that is
        // a stop, never `Optimal`. The point is still returned so it can be read.
        let status = if status == Status::Optimal {
            // the settled point — the same one every loop judged before it declared optimality
            // (`settle_basic_values`), so the audit can only disagree with a loop that never
            // reached it.
            self.core.settle_basic_values();
            if self.returned_point_is_feasible() {
                Status::Optimal
            } else {
                self.core.infeasible_point = true;
                Status::IterationLimit
            }
        } else {
            status
        };
        let stop_reason = self.derive_stop_reason(status);
        match status {
            Status::Optimal => {
                // Return the point the audit certified, UNCHANGED. Every `Optimal` reaching
                // this arm passed through the block above: resynced, twice-refined,
                // and audited against the model. A `recompute_basic_values()` here — the historical
                // "one clean resync before reporting" — would RESET the basic values to the raw
                // factorization solve, discarding the refinement and reintroducing exactly the
                // residual it removed (pilot87: a 9.0e-6 row activity, certified feasible by the
                // audit and then handed back infeasible). The point you audit must be the point
                // you return.
                let x: Vec<f64> = self.core.x[..self.core.n].to_vec();
                let objective = self.core.report_objective(&x);
                let row_duals = self.core.model_sense_duals();
                Solution {
                    status,
                    stop_reason,
                    stopped_by: self.stopped_by(stop_reason),
                    objective,
                    x,
                    iters: self.core.iters,
                    work: self.core.work_done(),
                    residual_refactorizes: self.core.residual_refactorizes,
                    drift_refactorizes: self.core.drift_refactorizes,
                    work_clock_refactorizes: self.core.basis_fact.work_clock_refactorizes(),
                    amortized_clock_refactorizes: self
                        .core
                        .basis_fact
                        .amortized_clock_refactorizes(),
                    pivot_threshold_escalations: self.core.pivot_threshold_escalations,
                    eta_budget_refactorizes: self.core.eta_budget_refactorizes,
                    refactorizes: self.core.refactorizes,
                    lu_fill_peak: self.core.lu_fill_peak,
                    lu_fill_first: self.core.lu_fill_first,
                    lu_fill_sum: self.core.lu_fill_sum,
                    xb_resyncs: self.core.xb_resyncs,
                    xb_adaptive_skips: self.core.xb_adaptive_skips,
                    #[cfg(feature = "stats")]
                    xb_lc_drift_max: self.core.xb_lc_drift_max,
                    #[cfg(feature = "stats")]
                    xb_lc_drift_buckets: self.core.xb_lc_drift_buckets,
                    #[cfg(feature = "stats")]
                    xb_pp_drift_max: self.core.xb_pp_drift_max,
                    #[cfg(feature = "stats")]
                    xb_pp_drift_buckets: self.core.xb_pp_drift_buckets,
                    xfold_sparse_folds: self.core.xb_sparse_folds,
                    xb_periodic_resyncs: self.core.xb_periodic_resyncs,
                    xb_periodic_skips: self.core.xb_periodic_skips,
                    singular_repairs: self.core.singular_repairs,
                    other_refactorizes: self.core.other_refactorizes,
                    col_ftran_sparse_routes: self.core.basis_fact.sparse_col_ftran_count(),
                    col_obs_feeds: self.core.basis_fact.col_obs_feed_count(),
                    adj_guard_relaxed_patches: self.core.basis_fact.adj_guard_relaxed_count(),
                    append_updates: self.core.basis_fact.append_update_count(),
                    packed_updates: self.core.basis_fact.packed_update_count(),
                    anchor_updates: self.core.basis_fact.anchor_update_count(),
                    shift_elim_updates: self.core.basis_fact.shift_elim_update_count(),
                    shift_elim_entries: self.core.basis_fact.shift_elim_entry_count(),
                    chuzr_set_scans: self.dual.chuzr_set_scans,
                    chuzr_maintained_scans: self.dual.chuzr_maintained_scans,
                    chuzr_list_scans: self.dual.chuzr_list_scans,
                    chuzr_list_rebuilds: self.dual.chuzr_list_rebuilds,
                    chuzr_list_refreshes: self.dual.chuzr_list_refreshes,
                    chuzr_list_cutoff_rebuilds: self.dual.chuzr_list_cutoff_rebuilds,
                    chuzr_taboo_rescans: self.dual.chuzr_taboo_rescans,
                    dse_rechooses: self.dual.dse_rechooses,
                    dse_recomputes: self.dual.dse_recomputes,
                    dse_batched_recomputes: self.dual.dse_batched_recomputes,
                    dse_refactor_sweeps: self.dual.dse_refactor_sweeps,
                    dse_exact_writes: self.dual.dse_exact_writes,
                    price_accumulate_projections: self.core.price_accumulate_projections,
                    perturb_bound_flip_applied: self.dual.perturb_bound_flip_applied,
                    perturb_before_phase1_applied: self.dual.perturb_before_phase1_applied,
                    perturb_warm_entry_applied: self.dual.perturb_warm_entry_applied,
                    perturb_warm_entry_declined: self.dual.perturb_warm_entry_declined,
                    perturb_basic_applied: self.dual.perturb_basic_applied,
                    perturb_nonbasic_applied: self.dual.perturb_nonbasic_applied,
                    crossing_cap_clamps: self.dual.crossing_cap_clamps.get(),
                    bfrt_g1_absorb_skips: self.dual.bfrt_g1_absorb_skips.get(),
                    crossing_cap_wide_ties: self.dual.crossing_cap_wide_ties.get(),
                    absorbed_crossings: self.dual.absorbed_crossings,
                    absorb_sparse_candidate_walks: self.dual.absorb_sparse_candidate_walks,
                    absorb_standing_walks: self.dual.absorb_standing_walks,
                    absorb_armed_at: self.dual.absorb_armed_at,
                    absorb_once_deferred: self.dual.absorb_once_deferred,
                    absorb_bounded_deferred: self.dual.absorb_bounded_deferred,
                    reopt_pricer: None,
                    reopt_form: None,
                    primal_pair_flips: self.primal.pair_flips,
                    primal_rhs_perturbed: self.primal.rhs_perturbed,
                    reopt_race: None,
                    reopt_race_work: None,
                    reopt_budget_abort: None,
                    reopt_root_restart: None,
                    reopt_tau_abort: None,
                    dual_entering_cost_shifts: self.dual.entering_cost_shifts,
                    dual_recompute_flips: self.dual.recompute_dual_flips,
                    dual_recompute_shifts: self.dual.recompute_dual_shifts,
                    dual_recompute_perturbations: self.dual.recompute_perturbations,
                    dual_small_pivot_rejects: self.dual.small_pivot_rejects.get(),
                    dual_unresolved_pivot_rejects: self.dual.unresolved_pivot_rejects,
                    dual_small_pivot_relaxed: self.dual.small_pivot_relaxed.get(),
                    hyper_cancels: self.core.basis_fact.hyper_cancels(),
                    hyper_triangle_dense_legs: self.core.basis_fact.hyper_triangle_dense_legs(),
                    solve_mark_walk_emits: self.core.basis_fact.solve_mark_walk_emits(),
                    invert_single_pass_inverts: self.core.basis_fact.invert_single_pass_inverts(),
                    dense_solve_lean_solves: self.core.basis_fact.dense_solve_lean_solves(),
                    dense_solve_seeded_solves: self.core.basis_fact.dense_solve_seeded_solves(),
                    dual_strip_rounds: self.dual.strip_rounds,
                    dual_strip_flips: self.dual.strip_flips,
                    exact_cleanup_pivots: self.dual.exact_cleanup_pivots,
                    dual_choices_dropped_after_repair: self.dual.stale_after_repair,
                    dual_strip_reshifts: self.dual.strip_reshifts,
                    dual_phase1_stale_entries: self.dual.phase1_stale_entries,
                    dual_phase1_strip_recomputes: self.dual.phase1_strip_recomputes,
                    devex_iters: self.dual.devex_iters,
                    devex_resets: self.dual.devex_resets,
                    dse_abandoned: self.dual.dse_abandoned,
                    dse_abandon_iter: self.dual.dse_abandon_iter,
                    positive_edge_overrides: self.dual.positive_edge_overrides,
                    dual_bland_picks: self.dual.bland_picks,
                    dual_ordinary_picks: self.dual.ordinary_picks,
                    #[cfg(feature = "stats")]
                    validation_btran_count: self.dual.validation_btran_count,
                    #[cfg(feature = "stats")]
                    bfrt_bp_total: self.dual.bfrt_bp_total.get(),
                    #[cfg(feature = "stats")]
                    bfrt_bp_consumed: self.dual.bfrt_bp_consumed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_calls: self.dual.bfrt_calls.get(),
                    #[cfg(feature = "stats")]
                    bfrt_bp_fixed: self.dual.bfrt_bp_fixed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_bp_fixed_logical: self.dual.bfrt_bp_fixed_logical.get(),
                    #[cfg(feature = "stats")]
                    bfrt_fixed_won_logical: self.dual.bfrt_fixed_won_logical.get(),
                    #[cfg(feature = "stats")]
                    bfrt_scanned_total: self.dual.bfrt_scanned_total.get(),
                    #[cfg(feature = "stats")]
                    bfrt_scanned_fixed: self.dual.bfrt_scanned_fixed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_fixed_won: self.dual.bfrt_fixed_won.get(),
                    #[cfg(feature = "stats")]
                    bfrt_g1_nonboxed: self.dual.bfrt_g1_nonboxed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_g1_absorb: self.dual.bfrt_g1_absorb.get(),
                    #[cfg(feature = "stats")]
                    bfrt_multi_group: self.dual.bfrt_multi_group.get(),
                    #[cfg(feature = "stats")]
                    validation_btran_support_sum: self.dual.validation_btran_support_sum,
                    #[cfg(feature = "stats")]
                    validation_btran_sparse_routable: self.dual.validation_btran_sparse_routable,
                    #[cfg(feature = "stats")]
                    validation_btran_routed_sparse: self.dual.validation_btran_routed_sparse,
                    #[cfg(feature = "stats")]
                    dse_cost_tau_density: self.dual.dse_cost_tau_density,
                    #[cfg(feature = "stats")]
                    dse_cost_ep_density: self.dual.dse_cost_ep_density,
                    #[cfg(feature = "stats")]
                    dse_cost_aq_density: self.dual.dse_cost_aq_density,
                    #[cfg(feature = "stats")]
                    dse_cost_ap_density: self.dual.dse_cost_ap_density,
                    #[cfg(feature = "stats")]
                    dse_cost_costly_iters: self.dual.dse_cost_costly_iters,
                    #[cfg(feature = "stats")]
                    dse_cost_eval_iters: self.dual.dse_cost_eval_iters,
                    #[cfg(feature = "stats")]
                    dse_cost_measure_max: self.dual.dse_cost_measure_max,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_calls: self.dual.chuzr_sweep_calls,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_nanos: self.dual.chuzr_sweep_nanos,
                    dual_cycle_breaks: self.dual.dual_cycle_breaks,
                    primal_cycle_breaks: self.primal.cycle_breaks,
                    primal_stall_perturbations: self.primal.stall_perturbations,
                    #[cfg(feature = "stats")]
                    degenerate_dual_pivots: self.dual.degenerate_dual_pivots,
                    #[cfg(feature = "stats")]
                    zero_primal_step_pivots: self.dual.zero_primal_step_pivots,
                    #[cfg(feature = "stats")]
                    recompute_wrongsign_buckets: self.dual.recompute_wrongsign_buckets,
                    #[cfg(feature = "stats")]
                    recompute_wrongsign_max: self.dual.recompute_wrongsign_max,
                    #[cfg(feature = "stats")]
                    first_recompute_flips: self.dual.first_recompute_flips,
                    #[cfg(feature = "stats")]
                    first_recompute_iters: self.dual.first_recompute_iters,
                    bound_flips: self.dual.bound_flips,
                    bound_flip_steps: self.dual.bound_flip_steps,
                    bound_flip_phase1_fell_back: self.dual.bound_flip_phase1_fell_back,
                    bound_flip_handoff_iters: self.dual.bound_flip_handoff_iters,
                    pace_check_trip_iter: self.dual.pace_check_trip_iter,
                    phase1_coldstart_flippable: self.dual.phase1_coldstart_flippable,
                    phase1_coldstart_shiftable: self.dual.phase1_coldstart_shiftable,
                    phase1_routed_costshift: self.dual.phase1_routed_costshift,
                    max_stall_since_commit: self.core.max_stall_since_commit,
                    phase1_stall_abandons: self.dual.phase1_stall_abandons,
                    phase1_abandoned_wall_secs: self.dual.phase1_abandoned_wall_secs,
                    phase1_abandoned_iters: self.dual.phase1_abandoned_iters,
                    farkas_ray: None,
                    phases: self.core.phases,
                    dse_weights,
                    basic_vars,
                    var_status,
                    crash_seated: self.core.crash_seated, // non-vacuity counter (0 unless the crash ran)
                    crash_abandoned: self.core.crash_abandoned, // abandon observable
                    phase1_dual_handoff: self.core.phase1_dual_handoff,
                    warm_restart_abandoned: self.core.warm_restart_abandoned,
                    node_shape_route: NodeShapeRoute::Off, // inc2: solve()/CLI overrides after routing
                    scaling_applied: false, // solve_scaled stamps it when the scaler fires
                    rescaled_after_row_check: false,
                    row_duals,
                    dualized: false,
                    adaptive_dse_batch: None, // the erased entry overrides after predicting
                    adaptive_refactor_clock: None, // likewise
                    slipstream_by_size: None, // inc6: likewise
                    adaptive_compound: None,  // likewise
                    adaptive_dualize: None,
                    adaptive_ft_chain: None, // likewise
                    ipm: None,
                    composition: self.composition(),
                }
            }
            Status::Infeasible | Status::Unbounded | Status::IterationLimit => {
                // On a dual-concluded `Infeasible`, materialize the Farkas ray from the seed — one
                // BTRAN here, nothing per-iteration. `None` for every other path.
                let farkas_ray = self.farkas_ray_from_seed();
                Solution {
                    status,
                    stop_reason,
                    stopped_by: self.stopped_by(stop_reason),
                    objective: f64::NAN,
                    x: self.core.x[..self.core.n].to_vec(),
                    iters: self.core.iters,
                    work: self.core.work_done(),
                    residual_refactorizes: self.core.residual_refactorizes,
                    drift_refactorizes: self.core.drift_refactorizes,
                    work_clock_refactorizes: self.core.basis_fact.work_clock_refactorizes(),
                    amortized_clock_refactorizes: self
                        .core
                        .basis_fact
                        .amortized_clock_refactorizes(),
                    pivot_threshold_escalations: self.core.pivot_threshold_escalations,
                    eta_budget_refactorizes: self.core.eta_budget_refactorizes,
                    refactorizes: self.core.refactorizes,
                    lu_fill_peak: self.core.lu_fill_peak,
                    lu_fill_first: self.core.lu_fill_first,
                    lu_fill_sum: self.core.lu_fill_sum,
                    xb_resyncs: self.core.xb_resyncs,
                    xb_adaptive_skips: self.core.xb_adaptive_skips,
                    #[cfg(feature = "stats")]
                    xb_lc_drift_max: self.core.xb_lc_drift_max,
                    #[cfg(feature = "stats")]
                    xb_lc_drift_buckets: self.core.xb_lc_drift_buckets,
                    #[cfg(feature = "stats")]
                    xb_pp_drift_max: self.core.xb_pp_drift_max,
                    #[cfg(feature = "stats")]
                    xb_pp_drift_buckets: self.core.xb_pp_drift_buckets,
                    xfold_sparse_folds: self.core.xb_sparse_folds,
                    xb_periodic_resyncs: self.core.xb_periodic_resyncs,
                    xb_periodic_skips: self.core.xb_periodic_skips,
                    singular_repairs: self.core.singular_repairs,
                    other_refactorizes: self.core.other_refactorizes,
                    col_ftran_sparse_routes: self.core.basis_fact.sparse_col_ftran_count(),
                    col_obs_feeds: self.core.basis_fact.col_obs_feed_count(),
                    adj_guard_relaxed_patches: self.core.basis_fact.adj_guard_relaxed_count(),
                    append_updates: self.core.basis_fact.append_update_count(),
                    packed_updates: self.core.basis_fact.packed_update_count(),
                    anchor_updates: self.core.basis_fact.anchor_update_count(),
                    shift_elim_updates: self.core.basis_fact.shift_elim_update_count(),
                    shift_elim_entries: self.core.basis_fact.shift_elim_entry_count(),
                    chuzr_set_scans: self.dual.chuzr_set_scans,
                    chuzr_maintained_scans: self.dual.chuzr_maintained_scans,
                    chuzr_list_scans: self.dual.chuzr_list_scans,
                    chuzr_list_rebuilds: self.dual.chuzr_list_rebuilds,
                    chuzr_list_refreshes: self.dual.chuzr_list_refreshes,
                    chuzr_list_cutoff_rebuilds: self.dual.chuzr_list_cutoff_rebuilds,
                    chuzr_taboo_rescans: self.dual.chuzr_taboo_rescans,
                    dse_rechooses: self.dual.dse_rechooses,
                    dse_recomputes: self.dual.dse_recomputes,
                    dse_batched_recomputes: self.dual.dse_batched_recomputes,
                    dse_refactor_sweeps: self.dual.dse_refactor_sweeps,
                    dse_exact_writes: self.dual.dse_exact_writes,
                    price_accumulate_projections: self.core.price_accumulate_projections,
                    perturb_bound_flip_applied: self.dual.perturb_bound_flip_applied,
                    perturb_before_phase1_applied: self.dual.perturb_before_phase1_applied,
                    perturb_warm_entry_applied: self.dual.perturb_warm_entry_applied,
                    perturb_warm_entry_declined: self.dual.perturb_warm_entry_declined,
                    perturb_basic_applied: self.dual.perturb_basic_applied,
                    perturb_nonbasic_applied: self.dual.perturb_nonbasic_applied,
                    crossing_cap_clamps: self.dual.crossing_cap_clamps.get(),
                    bfrt_g1_absorb_skips: self.dual.bfrt_g1_absorb_skips.get(),
                    crossing_cap_wide_ties: self.dual.crossing_cap_wide_ties.get(),
                    absorbed_crossings: self.dual.absorbed_crossings,
                    absorb_sparse_candidate_walks: self.dual.absorb_sparse_candidate_walks,
                    absorb_standing_walks: self.dual.absorb_standing_walks,
                    absorb_armed_at: self.dual.absorb_armed_at,
                    absorb_once_deferred: self.dual.absorb_once_deferred,
                    absorb_bounded_deferred: self.dual.absorb_bounded_deferred,
                    reopt_pricer: None,
                    reopt_form: None,
                    primal_pair_flips: self.primal.pair_flips,
                    primal_rhs_perturbed: self.primal.rhs_perturbed,
                    reopt_race: None,
                    reopt_race_work: None,
                    reopt_budget_abort: None,
                    reopt_root_restart: None,
                    reopt_tau_abort: None,
                    dual_entering_cost_shifts: self.dual.entering_cost_shifts,
                    dual_recompute_flips: self.dual.recompute_dual_flips,
                    dual_recompute_shifts: self.dual.recompute_dual_shifts,
                    dual_recompute_perturbations: self.dual.recompute_perturbations,
                    dual_small_pivot_rejects: self.dual.small_pivot_rejects.get(),
                    dual_unresolved_pivot_rejects: self.dual.unresolved_pivot_rejects,
                    dual_small_pivot_relaxed: self.dual.small_pivot_relaxed.get(),
                    hyper_cancels: self.core.basis_fact.hyper_cancels(),
                    hyper_triangle_dense_legs: self.core.basis_fact.hyper_triangle_dense_legs(),
                    solve_mark_walk_emits: self.core.basis_fact.solve_mark_walk_emits(),
                    invert_single_pass_inverts: self.core.basis_fact.invert_single_pass_inverts(),
                    dense_solve_lean_solves: self.core.basis_fact.dense_solve_lean_solves(),
                    dense_solve_seeded_solves: self.core.basis_fact.dense_solve_seeded_solves(),
                    dual_strip_rounds: self.dual.strip_rounds,
                    dual_strip_flips: self.dual.strip_flips,
                    exact_cleanup_pivots: self.dual.exact_cleanup_pivots,
                    dual_choices_dropped_after_repair: self.dual.stale_after_repair,
                    dual_strip_reshifts: self.dual.strip_reshifts,
                    dual_phase1_stale_entries: self.dual.phase1_stale_entries,
                    dual_phase1_strip_recomputes: self.dual.phase1_strip_recomputes,
                    devex_iters: self.dual.devex_iters,
                    devex_resets: self.dual.devex_resets,
                    dse_abandoned: self.dual.dse_abandoned,
                    dse_abandon_iter: self.dual.dse_abandon_iter,
                    positive_edge_overrides: self.dual.positive_edge_overrides,
                    dual_bland_picks: self.dual.bland_picks,
                    dual_ordinary_picks: self.dual.ordinary_picks,
                    #[cfg(feature = "stats")]
                    validation_btran_count: self.dual.validation_btran_count,
                    #[cfg(feature = "stats")]
                    bfrt_bp_total: self.dual.bfrt_bp_total.get(),
                    #[cfg(feature = "stats")]
                    bfrt_bp_consumed: self.dual.bfrt_bp_consumed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_calls: self.dual.bfrt_calls.get(),
                    #[cfg(feature = "stats")]
                    bfrt_bp_fixed: self.dual.bfrt_bp_fixed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_bp_fixed_logical: self.dual.bfrt_bp_fixed_logical.get(),
                    #[cfg(feature = "stats")]
                    bfrt_fixed_won_logical: self.dual.bfrt_fixed_won_logical.get(),
                    #[cfg(feature = "stats")]
                    bfrt_scanned_total: self.dual.bfrt_scanned_total.get(),
                    #[cfg(feature = "stats")]
                    bfrt_scanned_fixed: self.dual.bfrt_scanned_fixed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_fixed_won: self.dual.bfrt_fixed_won.get(),
                    #[cfg(feature = "stats")]
                    bfrt_g1_nonboxed: self.dual.bfrt_g1_nonboxed.get(),
                    #[cfg(feature = "stats")]
                    bfrt_g1_absorb: self.dual.bfrt_g1_absorb.get(),
                    #[cfg(feature = "stats")]
                    bfrt_multi_group: self.dual.bfrt_multi_group.get(),
                    #[cfg(feature = "stats")]
                    validation_btran_support_sum: self.dual.validation_btran_support_sum,
                    #[cfg(feature = "stats")]
                    validation_btran_sparse_routable: self.dual.validation_btran_sparse_routable,
                    #[cfg(feature = "stats")]
                    validation_btran_routed_sparse: self.dual.validation_btran_routed_sparse,
                    #[cfg(feature = "stats")]
                    dse_cost_tau_density: self.dual.dse_cost_tau_density,
                    #[cfg(feature = "stats")]
                    dse_cost_ep_density: self.dual.dse_cost_ep_density,
                    #[cfg(feature = "stats")]
                    dse_cost_aq_density: self.dual.dse_cost_aq_density,
                    #[cfg(feature = "stats")]
                    dse_cost_ap_density: self.dual.dse_cost_ap_density,
                    #[cfg(feature = "stats")]
                    dse_cost_costly_iters: self.dual.dse_cost_costly_iters,
                    #[cfg(feature = "stats")]
                    dse_cost_eval_iters: self.dual.dse_cost_eval_iters,
                    #[cfg(feature = "stats")]
                    dse_cost_measure_max: self.dual.dse_cost_measure_max,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_calls: self.dual.chuzr_sweep_calls,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_nanos: self.dual.chuzr_sweep_nanos,
                    dual_cycle_breaks: self.dual.dual_cycle_breaks,
                    primal_cycle_breaks: self.primal.cycle_breaks,
                    primal_stall_perturbations: self.primal.stall_perturbations,
                    #[cfg(feature = "stats")]
                    degenerate_dual_pivots: self.dual.degenerate_dual_pivots,
                    #[cfg(feature = "stats")]
                    zero_primal_step_pivots: self.dual.zero_primal_step_pivots,
                    #[cfg(feature = "stats")]
                    recompute_wrongsign_buckets: self.dual.recompute_wrongsign_buckets,
                    #[cfg(feature = "stats")]
                    recompute_wrongsign_max: self.dual.recompute_wrongsign_max,
                    #[cfg(feature = "stats")]
                    first_recompute_flips: self.dual.first_recompute_flips,
                    #[cfg(feature = "stats")]
                    first_recompute_iters: self.dual.first_recompute_iters,
                    bound_flips: self.dual.bound_flips,
                    bound_flip_steps: self.dual.bound_flip_steps,
                    bound_flip_phase1_fell_back: self.dual.bound_flip_phase1_fell_back,
                    bound_flip_handoff_iters: self.dual.bound_flip_handoff_iters,
                    pace_check_trip_iter: self.dual.pace_check_trip_iter,
                    phase1_coldstart_flippable: self.dual.phase1_coldstart_flippable,
                    phase1_coldstart_shiftable: self.dual.phase1_coldstart_shiftable,
                    phase1_routed_costshift: self.dual.phase1_routed_costshift,
                    max_stall_since_commit: self.core.max_stall_since_commit,
                    phase1_stall_abandons: self.dual.phase1_stall_abandons,
                    phase1_abandoned_wall_secs: self.dual.phase1_abandoned_wall_secs,
                    phase1_abandoned_iters: self.dual.phase1_abandoned_iters,
                    farkas_ray,
                    phases: self.core.phases,
                    dse_weights,
                    basic_vars,
                    var_status,
                    crash_seated: self.core.crash_seated, // non-vacuity counter (0 unless the crash ran)
                    crash_abandoned: self.core.crash_abandoned, // abandon observable
                    phase1_dual_handoff: self.core.phase1_dual_handoff,
                    warm_restart_abandoned: self.core.warm_restart_abandoned,
                    node_shape_route: NodeShapeRoute::Off, // inc2: solve()/CLI overrides after routing
                    scaling_applied: false, // solve_scaled stamps it when the scaler fires
                    rescaled_after_row_check: false,
                    row_duals: Vec::new(),
                    dualized: false,
                    adaptive_dse_batch: None, // the erased entry overrides after predicting
                    adaptive_refactor_clock: None, // likewise
                    slipstream_by_size: None, // inc6: likewise
                    adaptive_compound: None,  // likewise
                    adaptive_dualize: None,
                    adaptive_ft_chain: None, // likewise
                    ipm: None,
                    composition: self.composition(),
                }
            }
        }
    }

    /// Reconstruct the Farkas ray `y = sign·B⁻ᵀ e_row` from the [`farkas_seed`](DualSimplex::farkas_seed)
    /// recorded when the dual loop declared the primal infeasible — a single unit BTRAN (the same
    /// `ρ` shape the loop forms every iteration), signed. `None` when no seed was set (the primal
    /// driver, or a non-dual conclusion). The ray proves `yᵀA ≤ 0 < yᵀb` (Farkas' lemma); the
    /// caller validates it with [`farkas_ray_is_valid`].
    fn farkas_ray_from_seed(&self) -> Option<Vec<f64>> {
        let (row, sign) = self.dual.farkas_seed?;
        let mut e = vec![0.0; self.core.m];
        e[row] = 1.0;
        let mut y = vec![0.0; self.core.m];
        self.core
            .orchestrator
            .btran(&*self.core.basis_fact, &e, &mut y);
        for yi in &mut y {
            *yi *= sign;
        }
        Some(y)
    }
}
