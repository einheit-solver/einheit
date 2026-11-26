//! The **primal simplex driver** carved out of the `Solver` loop: the two-phase
//! primal (phase 1 drives out bound infeasibility, phase 2 optimizes), the pricing entry
//! (`price`/`reduced_cost`, delegating to the pluggable [`Pricing`] rule with the Bland
//! override), and the primal ratio test + entering bound-flip. Additional `impl Solver`
//! methods, moved verbatim; the loop in [`super`] and the dual driver call the shared
//! `phase2`/`price`/`reduced_cost`/feasibility helpers unchanged.

use super::*;

/// The long-step ratio test's answer (`Options::primal_long_step`): the exact test's outcome
/// shape, with the rows to flip left on `PrimalSimplex::flipped_rows`.
enum LongStep {
    Unbounded,
    Step {
        t: f64,
        leave: Option<(usize, f64, NonbasicAt)>,
    },
}

/// The long-step ratio test's tie band on the step length — the exact test's `TIE_TOL`, for the
/// largest-pivot tiebreak among the rows tied at the leaving breakpoint.
const LONG_STEP_TIE_TOL: f64 = 1e-9;

impl<'a> Solver<'a> {
    // --- Phase 1: minimize bound infeasibility ---------------------------------------------

    /// Drive the basis to primal feasibility. Returns `Some(status)` if the problem is proven
    /// infeasible or hits the iteration cap; `None` once a feasible basis is reached.
    pub(super) fn phase1(&mut self) -> Option<Status> {
        // phase 2's cycle mask is about its own objective; phase 1 prices every variable.
        self.cycle_unmask();
        let status = self.phase1_loop();
        // The widened bounds never outlive phase 1: whatever it returns is read against the true
        // ones (a feasible exit is re-read in the loop before it returns `None`).
        if self.primal.phase1_widened {
            self.phase1_restore_bounds();
        }
        status
    }

    /// Put back the bounds phase 1 widened at a stall and recompute the basic values from the
    /// true boxes.
    fn phase1_restore_bounds(&mut self) {
        self.primal.phase1_widened = false;
        self.restore_stall_bounds();
        self.core.recompute_basic_values();
    }

    /// The phase-1 loop. **A stall at a degenerate vertex** is broken as phase 2 breaks it: after as
    /// many pivots in a row as the basis has rows that leave the sum of infeasibilities where it
    /// was, the basic variables' bounds are widened by a small random amount (once per call, and
    /// only when phase 2 has not widened them already), which gives the ratio test a strict step.
    /// On Netlib's `klein2` phase 1 otherwise held the sum at 1,918.5 for 4,500 pivots and never
    /// left it. The true bounds come back before phase 1 reads feasibility or a certificate off
    /// them.
    fn phase1_loop(&mut self) -> Option<Status> {
        let mut stalled = 0usize;
        let mut last_inf = f64::INFINITY;
        // once per call: a second widening after the first was restored could alternate with the
        // restore forever (widened feasible, restored infeasible, stalled again).
        let mut widened_once = false;
        loop {
            // `primal_infeasibility` already measures each violation against the relative bar
            // (`bound_violation_tol`); a strictly-positive sum means some variable is still violating
            // beyond its own tolerance. Comparing the relative sum to a bare `feas` would re-introduce
            // the absolute bar fixes, so terminate as soon as the (already relatively-screened)
            // sum is zero.
            if self.core.singular_basis {
                return Some(Status::IterationLimit); // mid-solve singular refactorize
            }
            let inf = self.primal_infeasibility();
            if inf <= 0.0 {
                if self.primal.phase1_widened {
                    // feasible on the widened bounds: read the point against the true ones.
                    self.phase1_restore_bounds();
                    continue;
                }
                return None; // feasible — hand off to phase 2
            }
            if self.hit_resource_limit() {
                return Some(Status::IterationLimit);
            }
            if inf < last_inf - 1e-12 * last_inf.abs().max(1.0) {
                stalled = 0;
            } else {
                stalled += 1;
                if stalled >= self.core.m && !widened_once && self.primal.stall_bounds.is_empty() {
                    self.perturb_stall_bounds();
                    self.primal.phase1_widened = true;
                    widened_once = true;
                    stalled = 0;
                }
            }
            last_inf = inf;
            // the iteration's own passes: the infeasibility read, the phase-1 cost vector and
            // the gather of its basic costs (the pricing and the solves count themselves).
            self.core.charge(self.core.ntot + 3 * self.core.m);

            // Phase-1 cost: +1 for each basic var above its upper bound, −1 for each below its
            // lower bound, 0 otherwise. Duals price the entering variable against this objective.
            // The same relative bar as the termination test, so a variable the loop prices as
            // infeasible is exactly one the termination test still counts (no oscillation at the
            // tolerance boundary).
            let mut phase1_cost = vec![0.0; self.core.ntot];
            for i in 0..self.core.m {
                let b = self.core.basis[i];
                let tol =
                    self.bound_violation_tol(self.core.x[b], self.core.lo[b], self.core.hi[b]);
                if self.core.x[b] > self.core.hi[b] + tol {
                    phase1_cost[b] = 1.0;
                } else if self.core.x[b] < self.core.lo[b] - tol {
                    phase1_cost[b] = -1.0;
                }
            }

            let y = self.core.btran(&phase1_cost);
            let Some((q, dir)) = self.price(&phase1_cost, &y) else {
                // No improving direction, but the basis may be eta-chain-drifted: the reduced-cost
                // scan can spuriously find no entering on stale factors (the primal mirror of
                // the dual safeguard). Never declare Infeasible off a non-fresh basis — refactorize
                // and retry; only conclude on exact, freshly-factorized data.
                match self.phase1_handle_no_progress() {
                    Some(status) => return Some(status),
                    None => continue, // refactorized → re-price on fresh data (no iteration consumed)
                }
            };

            let col = self.core.ftran_col(q);
            let col = self.refactorize_if_drifted(q, col);
            if self.core.singular_basis {
                return Some(Status::IterationLimit); // mid-solve singular refactorize
            }
            if !self.phase1_step(q, dir, &col) {
                // Could not make progress (no blocking var and infeasibility cannot fall). On a drifted
                // basis this can be a spurious ratio-test failure, so apply the same fresh-factors gate
                // before concluding infeasible.
                match self.phase1_handle_no_progress() {
                    Some(status) => return Some(status),
                    None => continue, // refactorized → retry on fresh data
                }
            }
            self.core.recycle_col(col); // hand the entering column back to the pool
            self.core.iters += 1;
        }
    }

    /// **safeguard — primal phase-1 "no progress / no entering".** The primal mirror of the dual
    /// [`dual_handle_no_entering`](Self::dual_handle_no_entering): never declare `Infeasible`
    /// off a drifted basis. The phase-1 "no improving entering" / "ratio test cannot reduce
    /// infeasibility" signal is only trustworthy on **fresh, from-scratch factors** — an over-long eta
    /// chain can make the reduced-cost scan or the ratio test spuriously stall on a genuinely feasible
    /// LP (the false-`Infeasible` lottery). Returns:
    /// - `None` ⇒ the loop should `continue` — the factors were drifted, so we refactorized, resynced
    ///   the basic values, and the next loop turn re-prices on exact data (the stall often dissolves).
    /// - `Some(Status::Infeasible)` ⇒ on **fresh** factors (`eta_count() == 0`) the phase-1 objective
    ///   is still at a minimum with residual infeasibility, and a phase-1 ray passes the Farkas
    ///   check ([`phase1_ray_certifies`](Self::phase1_ray_certifies)).
    /// - `Some(Status::IterationLimit)` ⇒ a singular mid-solve refactorize — exit safely — or the
    ///   same minimum without a certifying ray (`infeasible_point` set).
    ///
    /// HiGHS's pillars 1+2 (read the verdict only off a fresh refactorization with no update since)
    /// map to the `eta_count() > 0` gate; pillar 3 (strip bound shifts/perturbations before declaring)
    /// puts back the bounds phase 1 widened at a stall, and the loop prices on from the true ones.
    fn phase1_handle_no_progress(&mut self) -> Option<Status> {
        // Pillars 1+2: if any eta updates have accumulated since the last from-scratch factor, the
        // data may be drifted. Reinvert, resync the basic values, and retry on exact data — no
        // conclusion is drawn on non-fresh factors.
        if self.core.basis_fact.eta_count() > 0 {
            // uncategorized primal no-progress drift-retry refactorize — count for the partition.
            self.core.other_refactorizes += 1;
            self.refactorize_basis();
            if self.core.singular_basis {
                return Some(Status::IterationLimit); // singular refactorize: exit safely
            }
            self.core.recompute_basic_values();
            return None; // continue: re-price / retry on the fresh basis
        }

        // Pillar 3: a minimum on bounds phase 1 widened is not the model's. Put the true bounds
        // back and price on from there.
        if self.primal.phase1_widened {
            self.phase1_restore_bounds();
            return None;
        }
        // Fresh factors. Recompute the basic values to be certain the infeasibility test reads exact
        // data (cheap — one FTRAN of the RHS), then confirm the model is still infeasible. If a fresh
        // resync cleared the violation, we are actually feasible: hand off to phase 2 (return `None`,
        // the loop top sees `primal_infeasibility() <= 0` and exits phase 1).
        self.core.recompute_basic_values();
        if self.primal_infeasibility() <= 0.0 {
            return None; // feasible after the fresh resync — not infeasible
        }
        // Fresh factors, exact values, no entering candidate, still infeasible: the phase-1 objective
        // is at its minimum with positive residual. That is a proof only if the phase-1 duals prove
        // it: on a feasible model whose basis is ill-conditioned, the phase-1 reduced costs can all
        // read non-improving while the residual is round-off (the Mészáros model stat96v1, which
        // has an optimum, ended its post-dual cleanup with 34 basics off by at most 3e-6). The
        // ray the phase-1 objective prices with is verified as the dual's is; one that does not
        // prove out ends the solve on an infeasible point, never `Infeasible`.
        if self.phase1_ray_certifies() {
            Some(Status::Infeasible)
        } else if self.phase1_rebuild_stricter() {
            None
        } else {
            self.core.infeasible_point = true;
            // The cold entry hands a primal-driver solve that ends here to the dual driver
            // (`Solution::phase1_dual_handoff`, read in `run_dual`).
            self.core.phase1_dual_handoff = self.core.opts.driver == Driver::Primal;
            Some(Status::IterationLimit)
        }
    }

    /// Rebuild the factorization at a stricter pivot threshold before an uncertified phase-1
    /// minimum is taken as final. A minimum whose residual no ray certifies can come from an
    /// ill-conditioned factorization: its basic values, and the phase-1 reduced costs priced on
    /// them, are only as accurate as the pivots it admitted. While the factorization can still
    /// raise its threshold, rebuild on the stricter one, settle the values, and let the loop price
    /// again. Returns `false` once the threshold is at its cap (or the factorization has none),
    /// so the verdict is given at most a few rebuilds later.
    fn phase1_rebuild_stricter(&mut self) -> bool {
        let threshold = self.core.basis_fact.escalate_pivot_threshold_hint();
        if threshold <= self.primal.phase1_verdict_threshold {
            return false;
        }
        self.primal.phase1_verdict_threshold = threshold;
        self.core.pivot_threshold_escalations += 1;
        self.core.other_refactorizes += 1;
        self.refactorize_basis();
        if self.core.singular_basis {
            return false;
        }
        self.core.settle_basic_values();
        true
    }

    /// Whether the phase-1 objective proves infeasibility: a Farkas certificate against the
    /// solver's working boxes ([`farkas_ray_certifies`]), in either sign, among the phase-1 dual
    /// vector `y = B⁻ᵀ c_B` (`c_B = +1` on a basic above its upper bound, `−1` below its lower,
    /// `0` otherwise) and the row of the most violated basic alone (`B⁻ᵀ e_p`, the ray the dual
    /// declares with).
    fn phase1_ray_certifies(&self) -> bool {
        let m = self.core.m;
        let mut cost = vec![0.0; m];
        let (mut worst, mut worst_row) = (0.0f64, None);
        for (i, c) in cost.iter_mut().enumerate() {
            let b = self.core.basis[i];
            let v = self.core.x[b];
            let (lo, hi) = (self.core.lo[b], self.core.hi[b]);
            let tol = self.bound_violation_tol(v, lo, hi);
            let viol = if v > hi + tol {
                *c = 1.0;
                v - hi
            } else if v < lo - tol {
                *c = -1.0;
                lo - v
            } else {
                0.0
            };
            if viol > worst {
                worst = viol;
                worst_row = Some(i);
            }
        }
        let n = self.core.n;
        let certifies = |ray: &mut [f64]| {
            let check = |r: &[f64]| {
                farkas_ray_certifies(
                    self.core.lp,
                    r,
                    self.core.opts.feasibility_tol,
                    &self.core.lo[..n],
                    &self.core.hi[..n],
                    &self.core.lo[n..],
                    &self.core.hi[n..],
                )
            };
            if check(ray) {
                return true;
            }
            ray.iter_mut().for_each(|v| *v = -*v);
            check(ray)
        };
        let mut y = vec![0.0; m];
        self.core
            .orchestrator
            .btran(&*self.core.basis_fact, &cost, &mut y);
        if certifies(&mut y) {
            return true;
        }
        let Some(p) = worst_row else { return false };
        let mut e = vec![0.0; m];
        e[p] = 1.0;
        self.core
            .orchestrator
            .btran(&*self.core.basis_fact, &e, &mut y);
        certifies(&mut y)
    }

    /// The feasibility tolerance for a single bound violation, made **relative** to the magnitude of
    /// the value and the bound it is compared against: `feas · (1 + max(|v|, |lo|, |hi|))`.
    ///
    /// A purely *absolute* tolerance (`feas`) is too strict on ill-conditioned or badly-scaled LPs:
    /// the achievable residual on a basic variable of magnitude `M`, recovered through a basis of
    /// condition `κ`, is on the order of `κ · ε · M` — which can exceed `feas` even though the point
    /// is genuinely feasible. On the Vandermonde system the solver stalls at a violation of
    /// `1.3e-7` on a variable of magnitude `~40`: above the absolute `1e-7` bar, so the feasible
    /// vertex is falsely rejected as `Infeasible` — but only `~3e-9` *relative*, comfortably inside
    /// this bar (`1e-7 · 41 ≈ 4e-6`). Scaling (part 2) is the deeper fix; this relative bar is the
    /// cheap, immediate one, and the two compose (scaling lowers `κ`, this bar grows with `M`). For
    /// a well-scaled variable near magnitude 1 the bar is `≈ 2·feas`, so it does not loosen the
    /// common case meaningfully.
    pub(super) fn bound_violation_tol(&self, v: f64, lo: f64, hi: f64) -> f64 {
        // Infinite bounds are never violated, so they must not inflate the scale (an `inf` bound
        // would make the bar `inf` and certify any violation against the *finite* bound). Only finite
        // magnitudes count.
        let finite = |x: f64| if x.is_finite() { x.abs() } else { 0.0 };
        let scale = finite(v).max(finite(lo)).max(finite(hi));
        self.core.opts.feasibility_tol * (1.0 + scale)
    }

    /// Sum of bound violations across the basic variables, each measured against a **relative**
    /// feasibility bar (see [`bound_violation_tol`](Self::bound_violation_tol)).
    pub(super) fn primal_infeasibility(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..self.core.m {
            let b = self.core.basis[i];
            let v = self.core.x[b];
            let tol = self.bound_violation_tol(v, self.core.lo[b], self.core.hi[b]);
            if v > self.core.hi[b] + tol {
                s += v - self.core.hi[b];
            } else if v < self.core.lo[b] - tol {
                s += self.core.lo[b] - v;
            }
        }
        s
    }

    /// One phase-1 pivot, single-breakpoint ratio test. `dir = +1` means the entering variable
    /// increases, `−1` decreases. We move the entering variable until the *first* event:
    ///
    /// * a **feasible** basic variable reaches one of its finite bounds (and would leave), or
    /// * an **infeasible** basic variable returns to its violated bound (becoming feasible — also a
    ///   valid leaving event, capping the step so infeasibility never overshoots), or
    /// * the entering variable reaches its own opposite bound (a bound flip, no basis change).
    ///
    /// Taking the minimum positive breakpoint guarantees the total infeasibility does not increase.
    /// Returns false if the step is unbounded (should not occur — phase 1 is bounded below by 0).
    fn phase1_step(&mut self, q: usize, dir: f64, col: &[f64]) -> bool {
        let feas = self.core.opts.feasibility_tol;
        // the walk reads every row of the column.
        self.core.charge(col.len());

        // The entering variable's own opposite-bound flip caps the step.
        let mut t_max = self.entering_bound_flip(q, dir);
        let mut leave: Option<(usize, f64, NonbasicAt)> = None;

        for (i, &ci) in col.iter().enumerate() {
            // d x_B[i] / dt = −dir * col[i].
            let delta = -dir * ci;
            if delta.abs() <= feas {
                continue;
            }
            let b = self.core.basis[i];
            let xb = self.core.x[b];

            // The bound this basic variable runs into, depending on its feasibility and direction.
            // The feasibility classification uses the same relative bar as `primal_infeasibility`, so
            // a variable counted infeasible here is exactly one the termination test still counts (a
            // variable inside its relative tolerance falls through to the feasible-leaving branches).
            let viol_tol = self.bound_violation_tol(xb, self.core.lo[b], self.core.hi[b]);
            let target: Option<(f64, NonbasicAt)> = if xb > self.core.hi[b] + viol_tol {
                // Above its upper bound. Moving down (delta < 0) it re-enters at hi.
                (delta < 0.0).then_some((self.core.hi[b], NonbasicAt::Upper))
            } else if xb < self.core.lo[b] - viol_tol {
                // Below its lower bound. Moving up (delta > 0) it re-enters at lo.
                (delta > 0.0).then_some((self.core.lo[b], NonbasicAt::Lower))
            } else if delta > 0.0 && self.core.hi[b].is_finite() {
                Some((self.core.hi[b], NonbasicAt::Upper))
            } else if delta < 0.0 && self.core.lo[b].is_finite() {
                Some((self.core.lo[b], NonbasicAt::Lower))
            } else {
                None
            };

            if let Some((bound, at)) = target {
                let t = ((bound - xb) / delta).max(0.0);
                if t < t_max {
                    t_max = t;
                    leave = Some((i, ci, at));
                }
            }
        }

        if !t_max.is_finite() {
            return false;
        }
        self.apply_step(q, dir, t_max, col, leave)
    }

    // --- Phase 2: optimize the real objective ----------------------------------------------

    pub(super) fn phase2(&mut self) -> Status {
        // A rule that owns every choice is asked through `select`, which the maintained path skips.
        if self.core.opts.primal_price_maintained && !self.primal.pricer.owns_choice() {
            return self.phase2_maintained();
        }
        let status = self.phase2_loop();
        // Every way out of the loop leaves the true bounds behind it.
        if self.primal.stall_bounds.is_empty() {
            status
        } else {
            self.restore_stall_bounds();
            self.core.recompute_basic_values();
            status
        }
    }

    /// [`phase2`](Self::phase2)'s loop.
    ///
    /// **A stall at a degenerate vertex.** A pivot whose step is within the feasibility tolerance
    /// moves no basic value and leaves the objective where it was. When the loop has made as many
    /// of those in a row as the basis has rows, it is walking the bases of one degenerate vertex,
    /// and a walk of that kind need not end: the cycle detector sees a repeated basis, not a walk
    /// through new ones, and the dual's cleanup of a cut-laden node LP spent a million pivots so.
    /// The loop then widens every basic variable's bounds by a small random amount, as HiGHS's
    /// primal simplex perturbs its bounds, which gives the vertex's basic variables distinct room
    /// and the ratio test a strict step. Once
    /// pricing finds no entering variable the true bounds come back, the point is recomputed, and
    /// a basic value outside its true box goes through phase 1 before the loop prices on. It
    /// happens once per call.
    fn phase2_loop(&mut self) -> Status {
        // Start phase 2 from a fresh Devex reference frame: phase 1 priced a different (infeasibility)
        // objective without maintaining weights, so the current nonbasic set is the right frame for
        // the real objective. Cheap, and keeps the approximation honest.
        self.primal.pricer.reset(self.core.ntot);
        // Discard any accumulated ratio-test tolerance drift entering phase 2 (no-op except EXPAND).
        self.primal.ratio.reset();
        // every from-scratch refactorize inside this loop (the eta-budget rebuild in
        // `apply_step`, the drift guard, a singular repair) resyncs `x_B` from fresh factors, and on
        // an ill-conditioned model the resynced basics can sit outside their boxes by more than the
        // tolerance — the chain's drift made real. This loop's contract is a primal-feasible basis,
        // so each such rebuild is followed by a feasibility read and, if needed, a phase-1 re-entry
        // before pricing on (the singular-repair case generalized: pilot87's cleanup walked
        // 691 pivots into a vertex the audit then rejected).
        let mut refactorizes_seen = self.core.refactorizes;
        let mut optimal_rounds = 0u32;
        // Pivots in a row whose step was within the feasibility tolerance, and whether this call
        // already perturbed the bounds.
        let mut stalled = 0usize;
        // bounds already widened (at phase-2 entry) count as this call's one widening: a second
        // would record the widened bounds as the true ones.
        let mut stall_perturbed = !self.primal.stall_bounds.is_empty();
        self.cycle_reset();
        loop {
            if self.core.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize
            }
            if self.hit_resource_limit() {
                return Status::IterationLimit;
            }
            if self.core.refactorizes != refactorizes_seen {
                refactorizes_seen = self.core.refactorizes;
                // a refactorization may have repaired the basis; the visited set restarts from it.
                self.cycle_reset();
                if self.primal_infeasibility() > 0.0 {
                    if let Some(status) = self.phase1() {
                        return status;
                    }
                    refactorizes_seen = self.core.refactorizes;
                    continue;
                }
            }
            // `self.core.cost` is immutable for the solve; take it out so the `&mut self` pricing call
            // doesn't alias it, then restore. Zero-copy (a Vec move each way).
            let cost = std::mem::take(&mut self.core.cost);
            let y = self.core.btran(&cost);
            // the gather of the basic costs (the solve and the pricing count themselves).
            self.core.charge(self.core.m);
            let entering = self.price(&cost, &y);
            self.core.cost = cost;

            let Some((q, dir)) = entering else {
                self.cycle_unmask();
                if !self.primal.stall_bounds.is_empty() {
                    // optimal on the widened bounds: take them back, then read the point against
                    // the true ones like any other.
                    self.restore_stall_bounds();
                    self.core.recompute_basic_values();
                    if self.primal_infeasibility() > 0.0 {
                        if let Some(status) = self.phase1() {
                            return status;
                        }
                        refactorizes_seen = self.core.refactorizes;
                    }
                    continue;
                }
                // price says optimal — but the maintained `x_B` may have drifted from the
                // vertex the factors describe. Resync and read feasibility once; a drifted-out
                // vertex goes back through phase 1 (bounded rounds, so two tolerances cannot make
                // the loop ping-pong), otherwise this is the optimum.
                if optimal_rounds < 3 {
                    optimal_rounds += 1;
                    // the settled point, not the maintained values — see `settle_basic_values`.
                    self.core.settle_basic_values();
                    if self.primal_infeasibility() > 0.0 {
                        if let Some(status) = self.phase1() {
                            return status;
                        }
                        refactorizes_seen = self.core.refactorizes;
                        continue;
                    }
                }
                return Status::Optimal;
            };
            // FTRAN the entering column, then refactorize if it has drifted — a drifted `col` could
            // otherwise mislead the ratio test (even into a false unbounded) before the count cap.
            let col = self.core.ftran_col(q);
            let repairs_before = self.core.singular_repairs;
            let col = self.refactorize_if_drifted(q, col);
            if self.core.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize
            }
            // a drift refactorize that REPAIRED a singular basis moved the vertex (structurals
            // evicted to bounds, logicals seated), and this loop's contract is a primal-feasible
            // basis. Re-establish it through phase 1 before pricing on — the entering column is
            // stale against the repaired basis either way.
            if self.core.singular_repairs != repairs_before && self.primal_infeasibility() > 0.0 {
                self.core.recycle_col(col);
                if let Some(status) = self.phase1() {
                    return status;
                }
                continue;
            }
            match self.primal_ratio_test(q, dir, &col) {
                RatioOutcome::Unbounded => return Status::Unbounded,
                RatioOutcome::Step { t, leave } => {
                    if t > self.core.opts.feasibility_tol {
                        stalled = 0;
                    } else {
                        stalled += 1;
                        if stalled >= self.core.m && !stall_perturbed {
                            stall_perturbed = true;
                            self.perturb_stall_bounds();
                            self.core.recycle_col(col);
                            continue;
                        }
                    }
                    // Capture the leaving variable + its row BEFORE apply_step mutates the basis, so
                    // the pricer's weight update sees the correct pivot. On a bound flip (leave is
                    // None) there is no basis change.
                    let leaving = leave.map(|(row, _, _)| (row, self.core.basis[row]));
                    if let Some((_, out)) = leaving
                        && self.cycle_detected(out, q)
                    {
                        self.core.recycle_col(col);
                        continue;
                    }
                    if !self.apply_step(q, dir, t, &col, leave) {
                        return Status::Optimal; // degenerate stall handled by Bland inside price
                    }
                    if self.core.singular_basis {
                        // Mid-step singular refactorize inside `apply_step`: same hole as
                        // the dual loop — `notify_pricer`'s pivot-row BTRAN would walk the dead
                        // factorization; exit before it exactly as the loop top would.
                        return Status::IterationLimit;
                    }
                    if let Some((_, out)) = leaving {
                        self.cycle_commit(out, q);
                    }
                    // Update the pricing rule's per-pivot state (no-op for Dantzig).
                    self.notify_pricer(q, leaving, &col);
                    // Advance the ratio rule's per-iteration state (no-op except EXPAND, whose
                    // working tolerance drifts one tick per accepted pivot).
                    self.primal.ratio.on_step();
                }
            }
            self.core.recycle_col(col); // hand the entering column back to the pool
            self.core.iters += 1;
            // path trace: one line per primal cleanup pivot (objective at the true costs, the
            // entering's reduced cost as priced, the step). Compiled out without `iter-profile`.
            #[cfg(feature = "iter-profile")]
            {
                use std::sync::OnceLock;
                static ON: OnceLock<bool> = OnceLock::new();
                if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some()) {
                    let obj: f64 = self
                        .core
                        .cost
                        .iter()
                        .zip(&self.core.x)
                        .map(|(c, x)| c * x)
                        .sum();
                    eprintln!("primal.trace iter={} obj={obj:.10e} q={q}", self.core.iters);
                }
            }
        }
    }

    /// Widen every basic variable's finite bounds outward by `(1 + r) · (|bound| + 1) ·`
    /// [`PERTURB_SCALE`], `r` uniform on `[0, 1)` from the cost perturbation's generator, keeping
    /// the true bounds in [`PrimalSimplex::stall_bounds`]. A fixed variable is left as it is. The
    /// basic values do not move, so the point stays feasible.
    pub(super) fn perturb_stall_bounds(&mut self) {
        let mut state: u64 = PERTURB_SEED;
        let mut next_rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        self.core.charge(self.core.m);
        for i in 0..self.core.m {
            let k = self.core.basis[i];
            let (lo, hi) = (self.core.lo[k], self.core.hi[k]);
            if lo == hi {
                continue;
            }
            self.primal.stall_bounds.push((k, lo, hi));
            let (r_lo, r_hi) = (next_rand(), next_rand());
            if lo.is_finite() {
                self.core.lo[k] = lo - (1.0 + r_lo) * (lo.abs() + 1.0) * PERTURB_SCALE;
            }
            if hi.is_finite() {
                self.core.hi[k] = hi + (1.0 + r_hi) * (hi.abs() + 1.0) * PERTURB_SCALE;
            }
        }
        self.primal.stall_perturbations += 1;
    }

    /// Put back the bounds [`perturb_stall_bounds`](Self::perturb_stall_bounds) widened, and seat
    /// every nonbasic variable on its true bound. The caller recomputes the basic values.
    fn restore_stall_bounds(&mut self) {
        for (k, lo, hi) in self.primal.stall_bounds.drain(..) {
            self.core.lo[k] = lo;
            self.core.hi[k] = hi;
        }
        self.core.charge(self.core.ntot);
        for k in 0..self.core.ntot {
            if let VarStatus::Nonbasic(at) = self.core.status[k] {
                self.core.x[k] = self.core.nonbasic_value(k, at);
            }
        }
    }

    // --- Pricing (entering variable) -------------------------------------------------------

    /// Choose the entering variable for objective `cost` and duals `y`. Delegates to the pluggable
    /// [`Pricing`] rule on reduced costs `d_k = cost_k − yᵀ a_k`, except under the **Bland
    /// override**: after many degenerate steps the driver bypasses the rule and takes the
    /// first-eligible index (smallest), which guarantees termination regardless of the pricer.
    /// Returns the entering variable and direction, or `None` at
    /// optimality for this objective.
    pub(super) fn price(&mut self, cost: &[f64], y: &[f64]) -> Option<(usize, f64)> {
        let tol = self.core.opts.optimality_tol;
        let use_bland = self.core.iters > (self.core.ntot as u64) * 8 + 200;
        // the pricing pass: every nonbasic column priced against `y`, then the rule's scan.
        self.core
            .charge(2 * self.core.ntot + self.core.col_csc.idx.len());
        // the movability screen: a fixed nonbasic cannot move and carries no sign
        // condition, so it is never a candidate (`Options::primal_fixed_screen`).
        let screen_fixed = self.core.opts.primal_fixed_screen;

        if use_bland {
            // Bland: first eligible nonbasic by index. Overrides the pricing rule for termination.
            for k in 0..self.core.ntot {
                let VarStatus::Nonbasic(at) = self.core.status[k] else {
                    continue;
                };
                if screen_fixed && self.core.lo[k] == self.core.hi[k] {
                    continue;
                }
                if self.primal.cycle_taboo.get(k).copied().unwrap_or(false) {
                    continue;
                }
                // judged at the per-variable tolerance (`dual_tol`), expressed by scaling
                // the reduced cost up by `tol / dual_tol[k]` — the same read the final check takes.
                let d = self.reduced_cost(k, cost, y)
                    * (tol / (self.core.dual_tol[k] * self.core.pricing_tol_factor));
                let dir = match at {
                    NonbasicAt::Lower if d < -tol => 1.0,
                    NonbasicAt::Upper if d > tol => -1.0,
                    NonbasicAt::Zero if d < -tol => 1.0,
                    NonbasicAt::Zero if d > tol => -1.0,
                    _ => continue,
                };
                return Some((k, dir));
            }
            return None;
        }

        // Fill the pricer's view: reduced cost per variable + a nonbasic-status projection.
        // the reduced cost is scaled up by `tol / dual_tol[k]` so the pricer's single
        // tolerance reads as the per-variable one — a wide-reach column's 1e-8 counts as the
        // candidate it is; the pricer's Devex score then weighs that scaled magnitude, which is
        // pricing in the column-scaled space the tolerance is defined in.
        for k in 0..self.core.ntot {
            match self.core.status[k] {
                // A screened fixed nonbasic is shown to the pricer as if basic: no candidate.
                VarStatus::Nonbasic(_) if screen_fixed && self.core.lo[k] == self.core.hi[k] => {
                    self.primal.status_view[k] = None;
                }
                // A variable the cycle detector masked is shown as if basic, likewise.
                VarStatus::Nonbasic(_)
                    if self.primal.cycle_taboo.get(k).copied().unwrap_or(false) =>
                {
                    self.primal.status_view[k] = None;
                }
                VarStatus::Nonbasic(at) => {
                    self.primal.reduced_buf[k] = self.reduced_cost(k, cost, y)
                        * (tol / (self.core.dual_tol[k] * self.core.pricing_tol_factor));
                    self.primal.status_view[k] = Some(at.into());
                }
                VarStatus::Basic => self.primal.status_view[k] = None,
            }
        }
        let view = PriceView {
            status: &self.primal.status_view,
            reduced_cost: &self.primal.reduced_buf,
            tol,
        };
        self.primal.pricer.select(&view)
    }

    /// Restart the visited-basis taboo from the current basis: phase 2's entry, and every
    /// refactorization inside it.
    fn cycle_reset(&mut self) {
        let mut h = 0u64;
        for &b in &self.core.basis {
            h ^= super::column_hash(b);
        }
        let p = &mut self.primal;
        p.cycle_hash = h;
        p.cycle_visited.clear();
        p.cycle_visited.insert(h);
        p.cycle_last = None;
        p.cycle_taboo.clear();
        p.cycle_taboo.resize(self.core.ntot, false);
        p.cycle_masked.clear();
        p.cycle_bad.clear();
    }

    /// Whether exchanging `out` for `q` would revisit a basis on the iteration right after another
    /// revisit, or is an exchange a detected cycle already took since the last refactorization;
    /// if so `q` is masked from pricing until the next pivot and `true` returned.
    fn cycle_detected(&mut self, out: usize, q: usize) -> bool {
        let p = &mut self.primal;
        if p.cycle_bad.contains(&(out, q)) {
            p.cycle_taboo[q] = true;
            p.cycle_masked.push(q);
            return true;
        }
        let next = p.cycle_hash ^ super::column_hash(out) ^ super::column_hash(q);
        if !p.cycle_visited.contains(&next) {
            return false;
        }
        let it = self.core.iters;
        if p.cycle_last.is_some_and(|last| it == last + 1) {
            p.cycle_taboo[q] = true;
            p.cycle_masked.push(q);
            p.cycle_bad.push((out, q));
            p.cycle_breaks += 1;
            return true;
        }
        p.cycle_last = Some(it);
        false
    }

    /// Record the committed exchange of `out` for `q` and lift the pricing mask.
    fn cycle_commit(&mut self, out: usize, q: usize) {
        let p = &mut self.primal;
        p.cycle_hash ^= super::column_hash(out) ^ super::column_hash(q);
        p.cycle_visited.insert(p.cycle_hash);
        self.cycle_unmask();
    }

    /// Lift the pricing mask.
    fn cycle_unmask(&mut self) {
        let p = &mut self.primal;
        for k in p.cycle_masked.drain(..) {
            p.cycle_taboo[k] = false;
        }
    }

    /// Reduced cost `d_k = cost_k − yᵀ a_k`.
    pub(super) fn reduced_cost(&self, k: usize, cost: &[f64], y: &[f64]) -> f64 {
        let mut d = cost[k];
        let (rows, vals) = self.core.col_csc.col(k);
        for (&row, &val) in rows.iter().zip(vals) {
            d -= y[row as usize] * val;
        }
        d
    }

    // --- Maintained pricing (`Options::primal_price_maintained`) ----------------------------

    /// Phase 2 pricing from **maintained reduced costs** and an **infeasibility list**. The same
    /// rule as [`phase2`](Self::phase2) — Devex over the eligible nonbasics, the exact ratio test,
    /// the shared step — with the three model-sized passes a pivot removed: no BTRAN for `y`, no
    /// reduced-cost recompute, and the pivot row formed once and walked over its support for the
    /// costs and the weights alike. The costs are refreshed from scratch at phase entry, after
    /// every refactorization, and once more before an empty list is believed to mean optimal.
    fn phase2_maintained(&mut self) -> Status {
        // an inherited frame (`Options::primal_inherit_weights`) is the weights the previous
        // solve on this handle left, restored at build; every other entry starts from a unit
        // frame.
        if !self.core.opts.primal_inherit_weights {
            self.primal.pricer.reset(self.core.ntot);
        }
        self.primal.ratio.reset();
        let mut refactorizes_seen = self.core.refactorizes;
        let mut optimal_rounds = 0u32;
        self.primal_refresh_reduced_costs();
        if self.core.opts.primal_rhs_perturb_base > 0.0 && self.primal_apply_rhs_perturbation() {
            // the perturbed right-hand sides move the basics, not the duals: `d` stands.
            self.core.recompute_basic_values();
        }
        loop {
            if self.core.singular_basis {
                return Status::IterationLimit;
            }
            if self.hit_resource_limit() {
                return Status::IterationLimit;
            }
            if self.core.refactorizes != refactorizes_seen {
                refactorizes_seen = self.core.refactorizes;
                if self.primal_infeasibility() > 0.0 {
                    if let Some(status) = self.phase1() {
                        return status;
                    }
                    refactorizes_seen = self.core.refactorizes;
                }
                // fresh factors: the maintained costs are re-read from them.
                self.primal_refresh_reduced_costs();
            }
            let mut entering = self.price_maintained();
            if entering.is_none() {
                // an empty list on maintained numbers is a claim; the refresh is the check.
                self.primal_refresh_reduced_costs();
                entering = self.price_maintained();
            }
            let Some((q, dir)) = entering else {
                if !self.primal.rhs_perturb.is_empty() {
                    // optimal on the perturbed right-hand sides: strip them, recompute the point,
                    // and clean up on the true ones — phase 1 if the point left its box, then
                    // this loop again, unperturbed (the mirror of the carry's strip and primal
                    // cleanup).
                    self.primal_strip_rhs_perturbation();
                    self.core.recompute_basic_values();
                    if self.primal_infeasibility() > 0.0
                        && let Some(status) = self.phase1()
                    {
                        return status;
                    }
                    refactorizes_seen = self.core.refactorizes;
                    self.primal_refresh_reduced_costs();
                    continue;
                }
                if optimal_rounds < 3 {
                    optimal_rounds += 1;
                    // the settled point, not the maintained values — see `settle_basic_values`.
                    self.core.settle_basic_values();
                    if self.primal_infeasibility() > 0.0 {
                        if let Some(status) = self.phase1() {
                            return status;
                        }
                        refactorizes_seen = self.core.refactorizes;
                        self.primal_refresh_reduced_costs();
                        continue;
                    }
                }
                return Status::Optimal;
            };
            let col = self.core.ftran_col(q);
            let refactorizes_before = self.core.refactorizes;
            let col = self.refactorize_if_drifted(q, col);
            if self.core.singular_basis {
                return Status::IterationLimit;
            }
            if self.core.refactorizes != refactorizes_before {
                // a drift or repair refactorize moved the factors (a repair may have moved the
                // vertex too): the loop top re-reads feasibility and the costs, then re-prices.
                self.core.recycle_col(col);
                continue;
            }
            let mut col = col;
            let long = self.core.opts.primal_long_step && !self.primal.pair.is_empty();
            let outcome = if long {
                self.primal_ratio_test_long(q, dir, &col, self.primal.d[q])
            } else {
                match self.primal_ratio_test(q, dir, &col) {
                    RatioOutcome::Unbounded => LongStep::Unbounded,
                    RatioOutcome::Step { t, leave } => LongStep::Step { t, leave },
                }
            };
            match outcome {
                LongStep::Unbounded => return Status::Unbounded,
                LongStep::Step { t, leave } => {
                    let mut t = t;
                    if long && !self.primal.flipped_rows.is_empty() {
                        // The long step's flips, on the basis the ratio test read: their costs'
                        // effect on every reduced cost (one solve for all of them), the step's
                        // fold, then each flip as a basis change in place; the entering column
                        // against the flipped basis has its flipped rows negated, and the pivot
                        // below is applied at a zero step on it.
                        self.primal_apply_flip_costs();
                        self.core.x[q] += dir * t;
                        // the step's fold walks every row of the column.
                        self.core.charge(col.len());
                        for (i, &ci) in col.iter().enumerate() {
                            let b = self.core.basis[i];
                            self.core.x[b] -= dir * ci * t;
                        }
                        let rows = std::mem::take(&mut self.primal.flipped_rows);
                        let mut ok = true;
                        for &i in &rows {
                            if !self.primal_flip_pair(i) {
                                ok = false;
                                break;
                            }
                            col[i] = -col[i];
                        }
                        self.primal.flipped_rows = rows;
                        self.primal.flipped_rows.clear();
                        if !ok {
                            self.core.recycle_col(col);
                            return Status::IterationLimit;
                        }
                        t = 0.0;
                    }
                    let leaving = leave.map(|(row, _, _)| (row, self.core.basis[row]));
                    let d_q = self.primal.d[q];
                    // the steepest-edge update's `w = B⁻ᵀ v`, `v` the entering column restricted
                    // to the frame, on the basis the pivot is applied to (after any flips), before
                    // the factorization moves.
                    let pse = !self.primal.pse_weight.is_empty() && leaving.is_some();
                    if pse {
                        let mut w = std::mem::take(&mut self.primal.pse_w);
                        let mut v = std::mem::take(&mut self.primal.pse_v);
                        // the restriction walks every row of the column.
                        self.core.charge(col.len());
                        self.primal_pse_restrict(&col, &mut v);
                        self.core.btran_dense(&v, &mut w);
                        self.primal.pse_v = v;
                        self.primal.pse_w = w;
                    }
                    if !self.apply_step(q, dir, t, &col, leave) {
                        self.core.recycle_col(col);
                        return Status::Optimal;
                    }
                    if self.core.singular_basis {
                        self.core.recycle_col(col);
                        return Status::IterationLimit;
                    }
                    match leaving {
                        Some((row, leaving_var)) => {
                            // the post-pivot row `α' = e_rᵀ B_newˉ¹ [A | −I] = α / α_q`: the costs
                            // move by `d_q · α'_j`, and the pricer reads the row it always has.
                            let pivot = col[row];
                            let mut alpha = std::mem::take(&mut self.core.alpha_buf);
                            self.core.compute_pivot_row(row, &mut alpha);
                            self.primal_update_reduced_costs(q, leaving_var, d_q, pivot, &alpha);
                            // the weights' update walks the same row again.
                            let row = if self.core.alpha_dense {
                                alpha.len()
                            } else {
                                self.core.alpha_touched.len()
                            };
                            self.core.charge(row);
                            if pse {
                                self.primal_pse_update(q, leaving_var, pivot, &alpha);
                            } else {
                                let info = PivotInfo {
                                    entering: q,
                                    leaving: Some(leaving_var),
                                    pivot,
                                    pivot_row: &alpha,
                                };
                                if self.core.alpha_dense {
                                    self.primal.pricer.on_pivot(&info);
                                } else {
                                    self.primal
                                        .pricer
                                        .on_pivot_support(&info, &self.core.alpha_touched);
                                }
                            }
                            self.core.alpha_buf = alpha;
                        }
                        None => {
                            // a bound flip: `q` stays nonbasic on its other side, where its
                            // reduced cost reads feasible; the list drops it at the next read.
                            if let VarStatus::Nonbasic(at) = self.core.status[q] {
                                self.primal.status_view[q] = Some(at.into());
                            }
                        }
                    }
                    self.primal.ratio.on_step();
                }
            }
            self.core.recycle_col(col);
            self.core.iters += 1;
        }
    }

    /// The reduced costs from scratch — one BTRAN, one pass over the column store — the status
    /// view with them, and the infeasibility list rebuilt from what they say.
    fn primal_refresh_reduced_costs(&mut self) {
        let ntot = self.core.ntot;
        let tol = self.core.opts.optimality_tol;
        let screen_fixed = self.core.opts.primal_fixed_screen;
        let cost = std::mem::take(&mut self.core.cost);
        let y = self.core.btran(&cost);
        // the refresh's work: the basic costs gathered, the vectors cleared, every column priced.
        self.core
            .charge(self.core.m + 3 * ntot + self.core.col_csc.idx.len());
        self.primal.d.clear();
        self.primal.d.resize(ntot, 0.0);
        self.primal.infeas.clear();
        self.primal.infeas_mark.clear();
        self.primal.infeas_mark.resize(ntot, 0);
        for k in 0..ntot {
            match self.core.status[k] {
                VarStatus::Basic => self.primal.status_view[k] = None,
                VarStatus::Nonbasic(_) if screen_fixed && self.core.lo[k] == self.core.hi[k] => {
                    self.primal.status_view[k] = None;
                }
                VarStatus::Nonbasic(at) => {
                    let d = self.reduced_cost(k, &cost, &y);
                    self.primal.d[k] = d;
                    let at: pricing::NonbasicAt = at.into();
                    self.primal.status_view[k] = Some(at);
                    if pricing::improving(at, d * (tol / self.core.dual_tol[k]), tol).is_some() {
                        self.primal.infeas.push(k as u32);
                        self.primal.infeas_mark[k] = 1;
                    }
                }
            }
        }
        self.core.cost = cost;
    }

    /// Choose the entering variable from the infeasibility list: the Devex score
    /// `d_k² / weight(k)` over the members still nonbasic and still wrong-signed, compacting the
    /// list as it reads. The Bland override of [`price`](Self::price) holds here too: after many
    /// degenerate steps the smallest eligible index enters, which guarantees termination.
    fn price_maintained(&mut self) -> Option<(usize, f64)> {
        let tol = self.core.opts.optimality_tol;
        let use_bland = self.core.iters > (self.core.ntot as u64) * 8 + 200;
        // The restricted steepest-edge frame mirrors the dual driver's row choice, which reads
        // every infeasibility against one tolerance; the per-column scaling below would re-rank
        // the candidates wherever a dual-form row column carries coefficients below one.
        let mirror = !self.primal.pse_y.is_empty();
        let mut list = std::mem::take(&mut self.primal.infeas);
        // the scan reads every member of the list.
        self.core.charge(list.len());
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = 0.0_f64;
        let mut best_index = usize::MAX;
        let mut kept = 0usize;
        for idx in 0..list.len() {
            let k = list[idx] as usize;
            let Some(at) = self.primal.status_view[k] else {
                self.primal.infeas_mark[k] = 0;
                continue;
            };
            let d = if mirror {
                self.primal.d[k]
            } else {
                self.primal.d[k] * (tol / self.core.dual_tol[k])
            };
            let Some((dir, mag)) = pricing::improving(at, d, tol) else {
                self.primal.infeas_mark[k] = 0;
                continue;
            };
            list[kept] = k as u32;
            kept += 1;
            if use_bland {
                if k < best_index {
                    best_index = k;
                    best = Some((k, dir));
                }
                continue;
            }
            let gamma = if self.primal.pse_weight.is_empty() {
                self.primal.pricer.weight(k)
            } else {
                self.primal.pse_weight[k]
            };
            let score = mag * mag / gamma;
            if score > best_score {
                best_score = score;
                best = Some((k, dir));
            }
        }
        list.truncate(kept);
        self.primal.infeas = list;
        best
    }

    /// The maintained costs after a basis change: `d_j −= d_q · α'_j` over the post-pivot row's
    /// support, the entering variable's cost zeroed, the leaving variable's set to `−d_q / α_q`
    /// exactly; every nonbasic that turns wrong-signed joins the list.
    fn primal_update_reduced_costs(
        &mut self,
        q: usize,
        leaving_var: usize,
        d_q: f64,
        pivot: f64,
        alpha: &[f64],
    ) {
        let tol = self.core.opts.optimality_tol;
        // the fold walks the post-pivot row: all of it when dense, its support otherwise.
        let row = if self.core.alpha_dense {
            alpha.len()
        } else {
            self.core.alpha_touched.len()
        };
        self.core.charge(row);
        if d_q != 0.0 {
            if self.core.alpha_dense {
                for (j, &aj) in alpha.iter().enumerate() {
                    if aj != 0.0 && j != q && j != leaving_var {
                        self.primal.d[j] -= d_q * aj;
                        self.primal_note_reduced_cost(j, tol);
                    }
                }
            } else {
                let touched = std::mem::take(&mut self.core.alpha_touched);
                for &ju in &touched {
                    let j = ju as usize;
                    if j != q && j != leaving_var {
                        self.primal.d[j] -= d_q * alpha[j];
                        self.primal_note_reduced_cost(j, tol);
                    }
                }
                self.core.alpha_touched = touched;
            }
        }
        self.primal.d[q] = 0.0;
        self.primal.status_view[q] = None;
        self.primal.d[leaving_var] = if pivot != 0.0 { -d_q / pivot } else { 0.0 };
        if let VarStatus::Nonbasic(at) = self.core.status[leaving_var] {
            let screen_fixed = self.core.opts.primal_fixed_screen;
            self.primal.status_view[leaving_var] =
                if screen_fixed && self.core.lo[leaving_var] == self.core.hi[leaving_var] {
                    None
                } else {
                    Some(at.into())
                };
            self.primal_note_reduced_cost(leaving_var, tol);
        }
    }

    /// After `d_j` moved: if `j` is a priced nonbasic whose cost is now wrong-signed and it is not
    /// on the list, list it. Members that turned feasible are dropped at the read.
    #[inline]
    fn primal_note_reduced_cost(&mut self, j: usize, tol: f64) {
        let Some(at) = self.primal.status_view[j] else {
            return;
        };
        if self.primal.infeas_mark[j] != 0 {
            return;
        }
        let d = self.primal.d[j] * (tol / self.core.dual_tol[j]);
        if pricing::improving(at, d, tol).is_some() {
            self.primal.infeas.push(j as u32);
            self.primal.infeas_mark[j] = 1;
        }
    }

    // --- The long-step ratio test (`Options::primal_long_step`) ------------------------------

    /// Hand the driver the `±` column pairs the long-step ratio test flips through
    /// (`PrimalSimplex::pair`): `pairs[k]` is the variable whose column is the negation of `k`'s,
    /// `u32::MAX` for none. Carried on the persisted parts across a handle's children.
    pub(super) fn set_primal_pairs(&mut self, pairs: Vec<u32>) {
        debug_assert!(
            pairs.is_empty() || pairs.len() == self.core.ntot,
            "a pair map covers every variable (n + m = {})",
            self.core.ntot
        );
        self.primal.pair = pairs;
    }

    /// The ratio test with the long step over the `±` pairs — the mirror of the bound-flipping
    /// dual ratio test. Breakpoints are the basic variables' bounds along the entering direction,
    /// walked in order of step length: a basic pair member driven to its zero lower bound with its
    /// partner nonbasic is **passed** — the row will be handed to the partner — and the objective's
    /// slope along the edge drops by the pair's width (`cost[b] + cost[partner]`, the primal
    /// column's `u − l`) times the row's rate; the walk stops at the first breakpoint that is not
    /// passable, or at the one where the slope would turn non-improving, and that row leaves (a
    /// largest-pivot tiebreak among the unflipped rows tied within `TIE_TOL` of it, as the exact
    /// test does). The passed rows are left in `PrimalSimplex::flipped_rows` for the caller to
    /// apply. The entering variable's own bound flip is a breakpoint like any other.
    fn primal_ratio_test_long(&mut self, q: usize, dir: f64, col: &[f64], d_q: f64) -> LongStep {
        let feas = self.core.opts.feasibility_tol;
        let opt = self.core.opts.optimality_tol;
        let mut bps = std::mem::take(&mut self.primal.breakpoints);
        bps.clear();
        // the collection reads every row of the column.
        self.core.charge(self.core.m);
        // indexes the basis, the bounds and the point beside `col` by row.
        #[allow(clippy::needless_range_loop)]
        for i in 0..self.core.m {
            let delta = -dir * col[i];
            if delta.abs() <= feas {
                continue;
            }
            let b = self.core.basis[i];
            let bound = if delta < 0.0 {
                self.core.lo[b]
            } else {
                self.core.hi[b]
            };
            if !bound.is_finite() {
                continue;
            }
            let t = ((bound - self.core.x[b]) / delta).max(0.0);
            bps.push((t, i as u32));
        }
        bps.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // the sort and the walk over the breakpoints.
        self.core.charge(2 * bps.len());
        let t_flip = self.entering_bound_flip(q, dir);
        let mut flips = std::mem::take(&mut self.primal.flipped_rows);
        flips.clear();
        let mut slope = d_q.abs();
        let mut stop: Option<(f64, Option<usize>)> = None;
        for &(t, iu) in &bps {
            if t > t_flip {
                stop = Some((t_flip, None));
                break;
            }
            let i = iu as usize;
            let b = self.core.basis[i];
            let delta = -dir * col[i];
            let p = self.primal.pair[b];
            let passable = delta < 0.0
                && self.core.lo[b] == 0.0
                && p != u32::MAX
                && matches!(self.core.status[p as usize], VarStatus::Nonbasic(_));
            if !passable {
                stop = Some((t, Some(i)));
                break;
            }
            let width = (self.core.cost[b] + self.core.cost[p as usize]) * delta.abs();
            if slope - width <= opt {
                stop = Some((t, Some(i)));
                break;
            }
            slope -= width;
            flips.push(i);
        }
        #[cfg(feature = "iter-profile")]
        {
            use std::sync::OnceLock;
            static ON: OnceLock<bool> = OnceLock::new();
            if *ON.get_or_init(|| std::env::var_os("EINHEIT_LONG_TRACE").is_some()) {
                let (first_t, first_w, first_pass) =
                    bps.first().map_or((0.0, 0.0, false), |&(t, iu)| {
                        let i = iu as usize;
                        let b = self.core.basis[i];
                        let p = self.primal.pair[b];
                        let delta = -dir * col[i];
                        let w = if p != u32::MAX {
                            (self.core.cost[b] + self.core.cost[p as usize]) * delta.abs()
                        } else {
                            f64::NAN
                        };
                        (t, w, delta < 0.0 && self.core.lo[b] == 0.0 && p != u32::MAX)
                    });
                eprintln!(
                    "long.trace iter={} q={q} d_q={d_q:.3e} bps={} flips={} stop={:?} slope_left={slope:.3e} first_t={first_t:.3e} first_width={first_w:.3e} first_passable={first_pass} t_flip={t_flip:.3e}",
                    self.core.iters,
                    bps.len(),
                    flips.len(),
                    stop
                );
            }
        }
        let out = match stop {
            None if t_flip.is_finite() => LongStep::Step {
                t: t_flip,
                leave: None,
            },
            None => {
                // every breakpoint passed with slope to spare: the edge is unbounded; the flips
                // are moot.
                flips.clear();
                LongStep::Unbounded
            }
            Some((t, None)) => LongStep::Step { t, leave: None },
            Some((t, Some(first))) => {
                let slack = LONG_STEP_TIE_TOL * (1.0 + t.abs());
                let mut best = first;
                let mut best_pivot = col[first].abs();
                for &(tj, ju) in &bps {
                    if tj > t + slack {
                        break;
                    }
                    let j = ju as usize;
                    if flips.contains(&j) {
                        continue;
                    }
                    if col[j].abs() > best_pivot {
                        best_pivot = col[j].abs();
                        best = j;
                    }
                }
                let at = if -dir * col[best] < 0.0 {
                    NonbasicAt::Lower
                } else {
                    NonbasicAt::Upper
                };
                LongStep::Step {
                    t,
                    leave: Some((best, col[best], at)),
                }
            }
        };
        self.primal.breakpoints = bps;
        self.primal.flipped_rows = flips;
        out
    }

    /// The flips' effect on the maintained reduced costs, on the basis the ratio test read and
    /// before any flip is applied: a flip in row `i` is the partner `p` entering that row with
    /// pivot `−1` and reduced cost `cost[b] + cost[p]`, so every reduced cost moves by
    /// `+width_i · (row i of B⁻¹[A | −I])`; all rows at once through one BTRAN of the
    /// width-weighted unit rows and one projection.
    fn primal_apply_flip_costs(&mut self) {
        let tol = self.core.opts.optimality_tol;
        let rows: Vec<(usize, f64)> = self
            .primal
            .flipped_rows
            .iter()
            .map(|&i| {
                let b = self.core.basis[i];
                let p = self.primal.pair[b] as usize;
                (i, self.core.cost[b] + self.core.cost[p])
            })
            .collect();
        self.core.btran_weighted_rows(&rows);
        let mut alpha = std::mem::take(&mut self.core.alpha_buf);
        self.core.project_pivot_row(&mut alpha);
        // the fold over the projected row: all of it when dense, its support otherwise.
        let row = if self.core.alpha_dense {
            alpha.len()
        } else {
            self.core.alpha_touched.len()
        };
        self.core.charge(row + rows.len());
        if self.core.alpha_dense {
            for (k, &ak) in alpha.iter().enumerate() {
                if ak != 0.0 && self.primal.status_view[k].is_some() {
                    self.primal.d[k] += ak;
                    self.primal_note_reduced_cost(k, tol);
                }
            }
        } else {
            let touched = std::mem::take(&mut self.core.alpha_touched);
            for &ku in &touched {
                let k = ku as usize;
                if self.primal.status_view[k].is_some() {
                    self.primal.d[k] += alpha[k];
                    self.primal_note_reduced_cost(k, tol);
                }
            }
            self.core.alpha_touched = touched;
        }
        self.core.alpha_buf = alpha;
    }

    /// Hand row `i` from its basic pair member `b` to the partner `p`: `p` basic at `−x_b`, `b`
    /// nonbasic at its zero lower bound with reduced cost `cost[b] + cost[p]` (feasible there),
    /// the factorization updated with `p`'s column — `−e_i` against the current basis — and
    /// refactorized when the update declines or the budget is spent. `false` on a singular
    /// refactorize.
    fn primal_flip_pair(&mut self, i: usize) -> bool {
        let b = self.core.basis[i];
        let p = self.primal.pair[b] as usize;
        let xb = self.core.x[b];
        self.core.x[p] = (-xb).max(0.0);
        self.core.x[b] = self.core.lo[b];
        self.core.status[b] = VarStatus::Nonbasic(NonbasicAt::Lower);
        self.core.status[p] = VarStatus::Basic;
        self.core.basis[i] = p;
        self.primal.status_view[p] = None;
        self.primal.status_view[b] =
            if self.core.opts.primal_fixed_screen && self.core.lo[b] == self.core.hi[b] {
                None
            } else {
                Some(pricing::NonbasicAt::Lower)
            };
        self.primal.d[p] = 0.0;
        self.primal.d[b] = self.core.cost[b] + self.core.cost[p];
        self.primal.pricer.on_pair_flip(b, p);
        if !self.primal.pse_weight.is_empty() {
            // the two columns have the same norm: the newly nonbasic member takes the partner's.
            let g = self.primal.pse_weight[p].max(self.primal_pse_floor());
            self.primal.pse_weight[b] = g;
            self.primal.pse_weight[p] = g;
        }
        self.primal.pair_flips += 1;
        if self.primal.flip_col.len() != self.core.m {
            self.primal.flip_col = vec![0.0; self.core.m];
        }
        self.primal.flip_col[i] = -1.0;
        let (rows, vals) = self.core.col_csc.col(p);
        let updated = self
            .core
            .basis_fact
            .update_csc(i, &self.primal.flip_col, rows, vals);
        self.primal.flip_col[i] = 0.0;
        self.core.rho_row = None;
        if !updated || self.core.basis_fact.needs_refactorize() {
            self.core.eta_budget_refactorizes += 1;
            self.refactorize_basis();
            if self.core.singular_basis {
                return false;
            }
            self.core.recompute_basic_values();
        }
        true
    }

    // --- The right-hand-side perturbation (`Options::primal_rhs_perturb_base`) ----------------

    /// Perturb the rows whose basic variable is one of a `±` pair, toward that variable's feasible
    /// side, by the default formula and generator — gated as the default warm-entry cost
    /// perturbation is gated: declined when the dual infeasibilities are few
    /// (`PERTURB_NEAR_OPTIMAL_COUNT`) and small (`PERTURB_NEAR_OPTIMAL_MAX`). Writes the rows'
    /// logicals' bounds and parked values; the caller recomputes the basics. `true` when any row
    /// was perturbed.
    // Perturb the rows whose basic variable is one of a `±` pair, toward that variable's
    // feasible side, by the carry's formula and generator — gated as the carry gates its
    // warm-entry cost perturbation: declined when the dual infeasibilities are few
    // (`PERTURB_NEAR_OPTIMAL_COUNT`) and small (`PERTURB_NEAR_OPTIMAL_MAX`). Writes the rows'
    // logicals' bounds and parked values; the caller recomputes the basics. `true` when any
    // row was perturbed.
    fn primal_apply_rhs_perturbation(&mut self) -> bool {
        let base = self.core.opts.primal_rhs_perturb_base;
        if base <= 0.0 || self.primal.pair.is_empty() {
            return false;
        }
        let tol = self.core.opts.optimality_tol;
        // the gate reads the infeasibility list.
        self.core.charge(self.primal.infeas.len());
        let mut num_inf = 0usize;
        let mut max_inf = 0.0f64;
        for &ku in &self.primal.infeas {
            let k = ku as usize;
            if self.primal.status_view[k].is_some() {
                let d = self.primal.d[k].abs() * (tol / self.core.dual_tol[k]);
                if d > tol {
                    num_inf += 1;
                    max_inf = max_inf.max(d);
                }
            }
        }
        if num_inf < PERTURB_NEAR_OPTIMAL_COUNT && max_inf < PERTURB_NEAR_OPTIMAL_MAX {
            return false;
        }
        let mut rng_state: u64 = PERTURB_SEED;
        let mut next_rand = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            (rng_state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = self.core.n;
        self.primal.rhs_perturb.clear();
        self.primal.rhs_perturb.resize(self.core.m, 0.0);
        // the application's passes over the rows.
        self.core.charge(2 * self.core.m);
        let mut applied = 0u64;
        for i in 0..self.core.m {
            let b = self.core.basis[i];
            if b >= n || self.primal.pair[b] == u32::MAX {
                continue;
            }
            let (rows, vals) = self.core.col_csc.col(b);
            // the pair member's row and sign: its column is `±e_row`.
            let Some((&row, &sign)) = rows.first().zip(vals.first()) else {
                continue;
            };
            let row = row as usize;
            let logical = n + row;
            let rhs = self.core.lo[logical];
            let xpert = (1.0 + next_rand()) * (rhs.abs() + 1.0) * base;
            // a `+e_row` member grows with the row's right-hand side, a `−e_row` member shrinks.
            let p = if sign > 0.0 { xpert } else { -xpert };
            self.primal.rhs_perturb[row] += p;
            self.core.lo[logical] += p;
            self.core.hi[logical] += p;
            if let VarStatus::Nonbasic(at) = self.core.status[logical] {
                self.core.x[logical] = self.core.nonbasic_value(logical, at);
            }
            applied += 1;
        }
        if applied == 0 {
            self.primal.rhs_perturb.clear();
            return false;
        }
        self.primal.rhs_perturbed += applied;
        true
    }

    // --- Exact primal steepest edge (`Options::primal_steepest_edge`) ------------------------

    /// Seed the exact steepest-edge weights (`PrimalSimplex::pse_weight`), one per variable,
    /// the frame's norm where the caller knows it and `1.0` where it does not; an empty vector
    /// turns the path off. Carried on the persisted parts across a handle's children.
    pub(super) fn set_primal_pse_weights(&mut self, weights: Vec<f64>) {
        debug_assert!(
            weights.is_empty() || weights.len() == self.core.ntot,
            "steepest-edge weights cover every variable (n + m = {})",
            self.core.ntot
        );
        self.primal.pse_weight = weights;
    }

    /// Restrict the steepest-edge frame to the `Y` columns (`PrimalSimplex::pse_y`): the weight
    /// becomes the norm of `B⁻¹a_k` over the basic positions a `Y` column holds, plus one for a
    /// `Y` column itself. An empty mask is the full norm. Not carried on the persisted parts —
    /// the caller sets it on every solve that prices on the frame.
    pub(super) fn set_primal_pse_mask(&mut self, is_y: Vec<bool>) {
        debug_assert!(
            is_y.is_empty() || is_y.len() == self.core.ntot,
            "steepest-edge mask covers every variable (n + m = {})",
            self.core.ntot
        );
        self.primal.pse_y = is_y;
    }

    /// The smallest weight the frame keeps: `1` under the full norm (which is at least one), the
    /// dual driver's floor under the restricted one (a `z` column's restricted norm can be tiny).
    fn primal_pse_floor(&self) -> f64 {
        if self.primal.pse_y.is_empty() {
            1.0
        } else {
            super::DSE_MIN_WEIGHT
        }
    }

    /// `v` = the entering column `B⁻¹a_q` (`col`, by basic position) restricted to the frame:
    /// zero at a position whose basic variable is not a `Y` column; a copy under the full norm.
    fn primal_pse_restrict(&self, col: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend_from_slice(col);
        if self.primal.pse_y.is_empty() {
            return;
        }
        for (v, &b) in out.iter_mut().zip(&self.core.basis) {
            if !self.primal.pse_y[b] {
                *v = 0.0;
            }
        }
    }

    /// The Forrest–Goldfarb update after a basis change with entering `q`, leaving `leaving_var`
    /// and pivot `α_q`, read off the post-pivot row `α' = α / α_q` (so `α'_j = α_j / α_q`) and
    /// `w = B⁻ᵀ v` taken before the pivot, `v` the entering column restricted to the frame: for
    /// every touched nonbasic `j`, `γ_j ← γ_j − 2 α'_j (a_jᵀw) + α'_j² γ̂_q` with `γ̂_q` the
    /// entering column's norm over the frame (its weight less the unit entry a `Y` column carries);
    /// the leaving variable takes `γ_q / α_q²`; the entering variable's weight is moot while
    /// basic. The recurrence is the same for both frames — the position the pivot changes hands
    /// on drops out of the restricted norm's update — so under the restricted frame the weights
    /// stay the primal's dual steepest-edge weights exactly, pivot for pivot. Floors: `1 + α'_j²`
    /// under the full norm, the dual driver's minimum under the restricted one.
    fn primal_pse_update(&mut self, q: usize, leaving_var: usize, pivot: f64, alpha: &[f64]) {
        if pivot == 0.0 {
            return;
        }
        let restricted = !self.primal.pse_y.is_empty();
        let floor = self.primal_pse_floor();
        let gamma_q = self.primal.pse_weight[q].max(floor);
        let gamma_q_frame = if restricted && self.primal.pse_y[q] {
            (gamma_q - 1.0).max(0.0)
        } else {
            gamma_q
        };
        let w = std::mem::take(&mut self.primal.pse_w);
        let touch = |this: &mut Self, j: usize| {
            if j == q || j == leaving_var {
                return;
            }
            let r = alpha[j];
            if r == 0.0 || this.primal.status_view[j].is_none() {
                return;
            }
            let (rows, vals) = this.core.col_csc.col(j);
            let mut ajw = 0.0;
            for (&i, &v) in rows.iter().zip(vals) {
                ajw += v * w[i as usize];
            }
            let g = this.primal.pse_weight[j] - 2.0 * r * ajw + r * r * gamma_q_frame;
            this.primal.pse_weight[j] = if restricted {
                g.max(floor)
            } else {
                g.max(1.0 + r * r)
            };
        };
        if self.core.alpha_dense {
            for j in 0..self.core.ntot {
                touch(self, j);
            }
        } else {
            let touched = std::mem::take(&mut self.core.alpha_touched);
            for &ju in &touched {
                touch(self, ju as usize);
            }
            self.core.alpha_touched = touched;
        }
        self.primal.pse_w = w;
        let inv = 1.0 / (pivot * pivot);
        self.primal.pse_weight[leaving_var] = if restricted {
            (gamma_q * inv).max(floor)
        } else {
            (gamma_q * inv).max(1.0 + inv)
        };
        self.primal.pse_weight[q] = 1.0;
    }

    /// Take the perturbation off the rows' logicals' bounds and parked values.
    fn primal_strip_rhs_perturbation(&mut self) {
        let n = self.core.n;
        let perturb = std::mem::take(&mut self.primal.rhs_perturb);
        for (row, &p) in perturb.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            let logical = n + row;
            self.core.lo[logical] -= p;
            self.core.hi[logical] -= p;
            if let VarStatus::Nonbasic(at) = self.core.status[logical] {
                self.core.x[logical] = self.core.nonbasic_value(logical, at);
            }
        }
    }

    // --- Ratio test (leaving variable) -----------------------------------------------------

    /// Bounded-variable primal ratio test for phase 2 — chooses the step length and the leaving
    /// variable through the pluggable [`RatioTest`] seam (ADR 0002 (Pluggable strategies)). Determines how far
    /// the entering variable `q` can move in direction `dir` before a basic variable hits a bound or
    /// `q` reaches its own opposite bound (a bound flip).
    ///
    /// The driver projects its per-*variable* state onto per-*row* slices (`basic_value/lower/upper`
    /// indexed by basis row) into reused scratch, builds a [`RatioView`], and lets the strategy pick
    /// the leave. The default rule is the Harris two-pass test
    /// ([`Options::primal_ratio_test`](crate::lp::Options::primal_ratio_test)); the exact
    /// min-ratio test with a largest-pivot tiebreak is the other; either way the choice never changes the optimum (any valid blocking row is a legal
    /// leave, correctness REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). The driver then snaps the leaving variable exactly onto
    /// its bound in [`apply_step`](Self::apply_step).
    fn primal_ratio_test(&mut self, q: usize, dir: f64, col: &[f64]) -> RatioOutcome {
        // the test's work: the projection below and the strategy's walk over the rows.
        self.core.charge(2 * self.core.m);
        // Project the basic variables' values and boxes onto per-row scratch slices the strategy
        // indexes by basis row (the driver's `x`/`lo`/`hi` are per variable).
        for i in 0..self.core.m {
            let b = self.core.basis[i];
            self.primal.basic_value_buf[i] = self.core.x[b];
            self.primal.basic_lower_buf[i] = self.core.lo[b];
            self.primal.basic_upper_buf[i] = self.core.hi[b];
        }
        let view = RatioView {
            col,
            basic_value: &self.primal.basic_value_buf,
            basic_lower: &self.primal.basic_lower_buf,
            basic_upper: &self.primal.basic_upper_buf,
            dir,
            entering_flip: self.entering_bound_flip(q, dir),
            feas_tol: self.core.opts.feasibility_tol,
        };
        match self.primal.ratio.choose(&view) {
            ratio_test::RatioOutcome::Unbounded => RatioOutcome::Unbounded,
            ratio_test::RatioOutcome::Step { t, leave } => RatioOutcome::Step {
                t,
                leave: leave.map(|(row, pivot, at)| (row, pivot, NonbasicAt::from(at))),
            },
        }
    }

    /// The step at which the entering variable would hit its *opposite* bound (a bound flip).
    /// `+∞` when that bound is infinite.
    fn entering_bound_flip(&self, q: usize, dir: f64) -> f64 {
        if dir > 0.0 {
            if self.core.hi[q].is_finite() {
                self.core.hi[q] - self.core.x[q]
            } else {
                f64::INFINITY
            }
        } else if self.core.lo[q].is_finite() {
            self.core.x[q] - self.core.lo[q]
        } else {
            f64::INFINITY
        }
    }

    // --- start-construction (crash) --------------------------------------------------

    /// **primal start-construction — the structural crash.** Rebuild the all-logical starting
    /// basis (`s` basic, every structural nonbasic at a bound) into a **nonsingular structural crash
    /// basis** by seating structural columns into a triangular / spanning-forest structure, and
    /// return how many were seated (the [`crash_seated`](crate::lp::simplex) non-vacuity count). Called
    /// from [`run`](Self::run) under `--set lp.simplex.method.use=primal --set lp.simplex.method.primal.start_crash=true` **before** the first
    /// factorization; the caller then factorizes the result and recomputes the basic values.
    ///
    /// **The mechanism.** Our own primal from the
    /// all-logical (all-slack) start pays a huge phase-1 arc on network-like node roots (`ic97` 970
    /// iters, 899 in phase 1): the all-lower point is deeply primal-infeasible (`ic97` 522/1046 rows
    /// violated) because *no* structural absorbs the row activity. Seating structural columns into a
    /// **spanning** basis lets the basic structurals take up that activity, so the recomputed `x_B`
    /// starts far closer to feasible — the mechanism GLOP's triangular crash exploits to solve the
    /// same root in **0** iterations, and it is robust to cost (GLOP reaches 0 under `initial_basis
    /// NONE` *and* `TRIANGULAR`), so this first slice is **cost-agnostic** (the spanning structure is
    /// the load-bearing half; a reduced-cost-sign column priority is a later refinement).
    ///
    /// **The construction (a nonsingular triangular crash — the classic Hellerman–Rarick / LTSF
    /// singleton cascade, bootstrapped by a network spanning forest).** The greedy "seat every column
    /// in some free row" transversal is *not* rank-safe: on `ic97` it seats a linearly-dependent
    /// basis whose exact rank-completion repair costs ~4 s (a 1046-row exact elimination). This
    /// construction is **nonsingular by construction** instead, so the factorize is a normal cheap LU
    /// and the repair never fires. Each column tracks its **free-row count** (support rows, within
    /// [`CRASH_PIVOT_TOL`], still covered by their slack). Two seat rules, driven by a work-queue that
    /// re-examines a column each time one of its rows is covered:
    /// - **singleton** (free-count 1): the column pivots on its unique free row, all its other
    ///   entries in already-covered rows — an **upper-triangular** column (no entry in a later-covered
    ///   row), so it can never break rank.
    /// - **forest edge** (free-count 2): the column joins two free rows in **different** union-find
    ///   components (a cycle — same component — is skipped), pivoting the larger-magnitude of the two;
    ///   a forest of such edges is linearly independent (graphic matroid), and covering one endpoint
    ///   cascades neighbours down toward the singleton rule.
    ///
    /// A column whose free-count never falls to 1 or 2 stays nonbasic at its bound (exactly the
    /// all-logical seat), so the crash only ever *improves* on all-slack. Same-optimum by construction
    /// — the crash changes only the starting vertex (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)); the caller's factorization +
    /// repair remain the correctness backstop for any residual dependency, and the
    /// [`crash_seated`](crate::lp::simplex) gate reads `singular_repairs == 0` to confirm the construction
    /// stayed rank-safe.
    pub(super) fn construct_crash_start(&mut self) -> usize {
        use std::collections::VecDeque;
        let n = self.core.n;
        let m = self.core.m;
        // `covered[r]`: row r now carries a structural pivot (its slack has left the basis).
        let mut covered = vec![false; m];
        // `free_count[j]`: how many of column j's tol-passing support rows are still free. Plus a
        // row → incident-structural-columns adjacency, so covering a row cheaply decrements its
        // neighbours (the cascade). Both built in one O(nnz) pass.
        let mut free_count = vec![0u32; n];
        // Total tol-passing arity (the initial free-count) — the forest-edge rule is restricted to
        // **pure 2-entry** columns (arity 2), the only ones a graphic-matroid forest keeps
        // independent; a higher-arity column with an entry in an already-covered row is NOT a graph
        // edge (its covered-row component can coincide with another column's and inject a dependency,
        // the `singular_repairs` bug), so it only ever seats through the upper-triangular
        // singleton rule once the cascade drops its free-count to 1.
        let mut arity = vec![0u32; n];
        let mut row_cols: Vec<Vec<usize>> = vec![Vec::new(); m];
        for j in 0..n {
            let (rows, vals) = self.core.col_csc.col(j);
            for (&row, &val) in rows.iter().zip(vals) {
                if val.abs() > CRASH_PIVOT_TOL {
                    free_count[j] += 1;
                    row_cols[row as usize].push(j);
                }
            }
            arity[j] = free_count[j];
        }
        let mut seated_col = vec![false; n];
        // Union-find over rows for the forest cycle test (path-halving find + size-agnostic union).
        let mut uf: Vec<usize> = (0..m).collect();
        // Seed the queue with every column already eligible (free-count 1 or 2), ascending index for
        // determinism (ADR 0003 (Benchmark harness orchestration)). Covering a row re-enqueues its neighbours as they become eligible.
        let mut queue: VecDeque<usize> = (0..n)
            .filter(|&j| free_count[j] == 1 || free_count[j] == 2)
            .collect();
        let mut seated = 0usize;
        while let Some(j) = queue.pop_front() {
            if seated_col[j] {
                continue; // already seated via an earlier (fresher) queue entry
            }
            // Decide the pivot row from the *current* free-count (rows may have been covered since
            // this entry was enqueued, so re-read it rather than trust the enqueue-time class).
            let pivot = match free_count[j] {
                1 => {
                    // Singleton: the unique free row. Upper-triangular — always rank-safe.
                    let mut p = None;
                    let (rows, vals) = self.core.col_csc.col(j);
                    for (&row, &val) in rows.iter().zip(vals) {
                        if !covered[row as usize] && val.abs() > CRASH_PIVOT_TOL {
                            p = Some(row as usize);
                            break;
                        }
                    }
                    p
                }
                2 if arity[j] == 2 => {
                    // Forest edge (pure 2-entry column): its two free rows. Seat iff they are in
                    // different components (else the edge closes a cycle → linearly dependent →
                    // skip). Pivot the larger. Higher-arity columns at free-count 2 fall through to
                    // the `_` arm and wait for the cascade to make them singletons (rank safety).
                    let mut rr = [(usize::MAX, 0.0f64); 2];
                    let mut k = 0;
                    let (rows, vals) = self.core.col_csc.col(j);
                    for (&row, &val) in rows.iter().zip(vals) {
                        if !covered[row as usize] && val.abs() > CRASH_PIVOT_TOL {
                            rr[k] = (row as usize, val.abs());
                            k += 1;
                            if k == 2 {
                                break;
                            }
                        }
                    }
                    let (r1, r2) = (rr[0].0, rr[1].0);
                    if uf_find(&mut uf, r1) == uf_find(&mut uf, r2) {
                        None // cycle — leave it; it may become a singleton once a row is covered
                    } else {
                        uf_union(&mut uf, r1, r2);
                        Some(if rr[0].1 >= rr[1].1 { r1 } else { r2 })
                    }
                }
                _ => None, // free-count 0 (over-covered) or ≥3 (not eligible yet)
            };
            let Some(row) = pivot else {
                continue;
            };
            self.crash_seat(j, row);
            seated_col[j] = true;
            seated += 1;
            covered[row] = true;
            // Cascade: covering `row` drops the free-count of each unseated column incident to it;
            // any that reaches the eligible band (1 or 2) is (re-)enqueued.
            for &j2 in &row_cols[row] {
                if seated_col[j2] || free_count[j2] == 0 {
                    continue;
                }
                free_count[j2] -= 1;
                if free_count[j2] == 1 || free_count[j2] == 2 {
                    queue.push_back(j2);
                }
            }
        }
        seated
    }

    /// Seat structural column `j` basic in `row`, displacing that row's logical (`n + row`) to a
    /// finite bound (or 0 if free). The crash only ever pivots an **uncovered** row, whose basic
    /// variable is still its own logical by the all-logical-start invariant. A helper for
    /// [`construct_crash_start`](Self::construct_crash_start).
    fn crash_seat(&mut self, j: usize, row: usize) {
        let logical = self.core.n + row;
        debug_assert_eq!(
            self.core.basis[row], logical,
            ": a free row's basic variable must still be its logical slack"
        );
        let at = if self.core.lo[logical].is_finite() {
            NonbasicAt::Lower
        } else if self.core.hi[logical].is_finite() {
            NonbasicAt::Upper
        } else {
            NonbasicAt::Zero
        };
        self.core.status[logical] = VarStatus::Nonbasic(at);
        self.core.x[logical] = self.core.nonbasic_value(logical, at);
        self.core.status[j] = VarStatus::Basic;
        self.core.basis[row] = j;
    }
}

/// Union-find `find` with path halving — the crash's forest cycle test (rows as nodes).
fn uf_find(uf: &mut [usize], mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

/// Union-find `union` (attach the root of `a`'s tree under `b`'s root) for the crash forest.
fn uf_union(uf: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(uf, a);
    let rb = uf_find(uf, b);
    if ra != rb {
        uf[ra] = rb;
    }
}

#[cfg(test)]
mod phase1_certificate_tests {
    use super::*;
    use crate::lp::dual_phase1::BoundFlipPhase1;
    use crate::lp::dual_ratio_test::DualBfrtRatio;
    use crate::model::{Model, Sense};

    /// `x0 + x1 = rhs` with `x0, x1 ∈ [0, 1]`: feasible exactly when `0 ≤ rhs ≤ 2`.
    fn one_row(rhs: f64) -> Model {
        Model {
            name: "phase1-certificate".into(),
            sense: Sense::Minimize,
            obj: vec![0.0, 0.0],
            obj_offset: 0.0,
            col_ptr: vec![0, 1, 2],
            row_idx: vec![0, 0],
            val: vec![1.0, 1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![1.0, 1.0],
            row_lower: vec![rhs],
            row_upper: vec![rhs],
            col_type: Vec::new(),
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["c0".into()],
        }
    }

    /// A solver on the all-logical basis, fresh factors: the slack is basic and violated (both
    /// structurals sit at `0`). Calling the phase-1 handler on it stands in for a pricing pass that
    /// found no improving candidate, which is the state a tolerance-bound stall reaches on a
    /// feasible model.
    fn stalled(lp: &Model) -> Solver<'_> {
        let opts = Box::leak(Box::new(Options {
            driver: Driver::Primal,
            presolve: PresolveMode::Off,
            ..Options::default()
        }));
        let mut s = Solver::new(
            lp,
            opts,
            Box::new(SparseLu::new(lp.num_rows())),
            Box::new(Devex::new()),
            Box::new(ratio_test::Standard),
            Box::new(Serial),
            DualCaps::of::<DualBfrtRatio, BoundFlipPhase1>(NativePricer::SteepestEdge).into(),
        );
        s.refactorize_basis();
        assert!(
            !s.core.singular_basis,
            "the all-logical basis is nonsingular"
        );
        assert_eq!(s.core.basis_fact.eta_count(), 0, "fresh factors");
        s
    }

    /// The handler's answer once it gives one: a `None` asks the loop to price again, which on
    /// this stall finds nothing, so the handler is asked again (a bounded number of times).
    fn phase1_verdict(lp: &Model) -> Option<Status> {
        let mut s = stalled(lp);
        for _ in 0..8 {
            if let Some(status) = s.phase1_handle_no_progress() {
                return Some(status);
            }
        }
        None
    }

    /// A stall on a feasible model is not a proof: the phase-1 rays do not certify, so the solve
    /// ends on an infeasible point.
    // Before the certificate check this returned `Infeasible`.
    #[test]
    fn a_stall_on_a_feasible_model_is_not_declared_infeasible() {
        let verdict = phase1_verdict(&one_row(1.0));
        assert_eq!(
            verdict,
            Some(Status::IterationLimit),
            "x0 + x1 = 1 is feasible; phase 1 holds no certificate"
        );
    }

    /// The same state on an infeasible model is still a proof: the row's activity is at most `2`
    /// against a right-hand side of `3`, and the phase-1 ray certifies it.
    #[test]
    fn the_same_state_on_an_infeasible_model_is_declared_infeasible() {
        let verdict = phase1_verdict(&one_row(3.0));
        assert_eq!(verdict, Some(Status::Infeasible));
    }

    /// An uncertified minimum is read again on a factorization rebuilt at a stricter pivot
    /// threshold before it ends the solve, and only once the threshold is at its cap does it end
    /// it. stat96v1's post-dual cleanup stopped on 34 basics off by at most 3e-6 at the default
    /// threshold and ended the solve as a numerical failure; rebuilt at the stricter one, the
    /// cleanup prices on.
    // Before the rebuild the first call returned `IterationLimit`.
    #[test]
    fn an_uncertified_minimum_is_read_again_on_a_stricter_factorization() {
        let lp = one_row(1.0);
        let mut s = stalled(&lp);
        assert_eq!(
            s.phase1_handle_no_progress(),
            None,
            "the first uncertified minimum rebuilds and prices again"
        );
        assert_eq!(s.core.pivot_threshold_escalations, 1);
        assert!(s.primal.phase1_verdict_threshold > 0.1);
        assert!(!s.core.infeasible_point);
        assert_eq!(
            s.phase1_handle_no_progress(),
            Some(Status::IterationLimit),
            "at the threshold's cap the minimum ends the solve"
        );
        assert!(s.core.infeasible_point);
        assert_eq!(s.core.pivot_threshold_escalations, 1);
    }
}
