//! **Dual steepest-edge (DSE) reference weights** and **positive-edge compatibility
//! pricing** — the dual leaving-row weighting machinery carved out of the `Solver` driver
//! These are additional `impl Solver` methods, moved verbatim; the entry points
//! ([`super::Solver::dual_choose_leaving`] etc.) call them unchanged.
//!
//! - DSE: form `τ = B⁻¹ρ`, the Forrest–Goldfarb rank-1 weight update, the exact whole-vector
//!   recompute, and the periodic-reset cadence.
//! - Positive-edge: the seeded random `ρ_j` and the per-row compatibility-partition refresh.
//!
//! This module indexes its row-space and per-variable vectors through the debug-checked
//! [`IndexUnchecked`] accessors: every index is in range by construction.
//! - **DSE recurrence** (`dse_update`, `recompute_dse_weights`): the leaving row `p` and the
//!   entering-column FTRAN image `col` (`= B⁻¹a_q`, `vec![0.0; m]`), the reference weights
//!   `dse_weight` (`vec![1.0; m]`), and `dse_tau.values` (`SparseVec::zeros(m)`) are all length `m`,
//!   and the sweep counter runs `0..col.len() == m`.
//! - **positive-edge** (`positive_edge_refresh`): `status`/`dual_d` are the per-variable vectors
//!   (length `ntot`) indexed over the `0..ntot` loop; `cols` (length `ntot`) likewise; the row-space
//!   `positive_edge_agg`/`positive_edge_w` (`vec![…; m]`) are indexed by a stored CSC row id
//!   (`row < m`, model-validated at load) and the `0..positive_edge_compatible.len() == m` loop.

use super::*;
use crate::lp::unchecked::IndexUnchecked;

/// **cost criterion, ratio term — the bar.** `(τ density / densest unavoidable solve density)²`
/// above this declares DSE disproportionate: its extra solve is ~31× denser than the solves
/// pivoting forces anyway. **Provisional** — a published constant, not fitted for this solver.
// **cost criterion, ratio term — the bar** (the same bar HiGHS holds its own affordability
// ratio to). `(τ density / densest unavoidable solve density)²` above this declares DSE
// disproportionate: its extra solve is ~31× denser than the solves pivoting forces anyway.
// **Provisional** — HiGHS's constant, adopted unfitted (their fallback and ours differ, so their
// bar carries their assumptions). Fitting is a forge step, not a suite step.
const DSE_ABANDON_MEASURE_LIMIT: f64 = 1000.0;

/// **cost criterion, ratio term — the density floor** (the same floor HiGHS holds its own ratio to). Stops
/// a hyper-sparse `τ` from tripping the bar purely because the denominator is smaller still: a ratio
/// between two tiny numbers says nothing about cost. **Provisional**, HiGHS's value.
const DSE_ABANDON_MIN_TAU_DENSITY: f64 = 0.01;

/// **cost criterion, absolute term — the density floor.** The reason the criterion is not a pure
/// ratio: a ratio answers *"is this disproportionate?"* and is blind to an instance where
/// everything is dense, which is exactly where the absolute time is. **Provisional**: an
/// order-of-magnitude starting point, not a fit.
// **cost criterion, absolute term — the density floor.** Ours, not HiGHS's, and the reason
// the criterion is not a pure ratio: a ratio answers *"is this disproportionate?"* and is blind to
// an instance where everything is dense, which is exactly where the absolute time is
// (fastxgemm scored 3.5 against a bar of 1000 while dropping DSE there won 2.02×).
// **Provisional**: an order-of-magnitude starting point read off the measured cells, never a fit.
pub(super) const DSE_ABANDON_ABS_MIN_TAU_DENSITY: f64 = 0.10;

/// **cost criterion, absolute term — the support floor.** `τ` must touch this many entries per
/// pivot, in absolute units (`density · m`), before its cost counts as large rather than merely
/// disproportionate. **Provisional**: the margin between the models it should and should not fire
/// on is thin, so this is not yet a calibration.
// **cost criterion, absolute term — the support floor.** `τ` must touch this many entries per
// pivot, in absolute units (`density · m`), before its cost counts as large rather than merely
// disproportionate. **Provisional**: the measured cells put fastxgemm at ≈5900 and CMS750_4 at
// ≈2367 on the firing side against greenbea ≈1608 and degen3 ≈1350 on the other, so a bar here
// separates them — but neos-3024952-loue sits at ≈1990, half a percent under, and a margin that
// thin is not a calibration. It is the first constant the forge fitting must replace.
pub(super) const DSE_ABANDON_ABS_MIN_TAU_SUPPORT: f64 = 2000.0;

/// **sustained guard — the costly fraction** (HiGHS's `0.05`). The criterion must hold on more
/// than this share of the evaluated iterations before the switch fires, so a momentary dense patch
/// cannot abandon a pricer for the whole solve. **Provisional**, HiGHS's value.
const DSE_ABANDON_COSTLY_FRACTION: f64 = 0.05;

/// **sustained guard — the iteration precondition** (HiGHS's `0.1`). No switch before
/// `0.1·(n+m)` pivots have run: the EWMAs need to have seen a representative stretch of the solve,
/// and an instance that finishes inside the warm-up never had a pricing problem worth solving.
/// **Provisional**, HiGHS's value.
const DSE_ABANDON_MIN_ITER_FRACTION: f64 = 0.1;

impl<'a> Solver<'a> {
    /// DSE step 1: form the **DSE column** `τ = B⁻¹ρ` (cached in `dse_tau`) from the `ρ = B⁻ᵀe_p` left
    /// in `rho_buf` by the accepting [`btran_leaving_row`](SimplexCore::btran_leaving_row) — one extra FTRAN,
    /// DSE's whole marginal cost over Dantzig. Hyper-sparse when `ρ` is sparse. The exact pivotal weight
    /// `ρᵀρ` is **not** formed here — it was already returned by `btran_leaving_row` for the CHUZR
    /// validation. No-op under Dantzig (`dse_weight` empty).
    pub(super) fn dse_form_tau(&mut self) {
        // the `τ` solve belongs to steepest-edge alone. The capability is tested first so a
        // non-DSE pricer — Dantzig, or the Devex arm that owns a non-empty `dse_weight` of its own —
        // leaves on the first, perfectly predicted test.
        // `dse_abandoned` is the third exit and the point of the whole switch: after it latches this
        // FTRAN — DSE's entire marginal cost over Dantzig — is simply not performed again.
        if !self.dual.caps.steepest_edge
            || self.dual.dse_weight.is_empty()
            || self.dual.dse_abandoned
        {
            return;
        }
        self.core.orchestrator.ftran_sparse_dense_ok(
            &*self.core.basis_fact,
            &self.core.rho_buf,
            &mut self.dual.dse_tau,
        );
        // Affordability sensor: τ's OWN result density (the same density HiGHS tracks for its own
        // DSE row solve). `index.len()` is an O(1) read, not a scan.
        // Always live: the τ EWMA is a decision input — the persistent handle's
        // `ReoptEdgeWeight::Auto` reads the parent's final value to pick the child's pricer — so
        // it is algorithm-essential state, one division per pivot, not instrumentation.
        let support = self.dual.dse_tau.support_len();
        self.dual.dse_cost_tau_density =
            Self::dse_cost_ewma(self.dual.dse_cost_tau_density, support, self.core.m);
    }

    /// Whether the per-role density sensor is being maintained on this solve.
    ///
    /// Two independent reasons, and the distinction is the whole instrumentation question. Under
    /// `stats` the densities are a **readout** and the build is a measurement build. Under
    /// [`dse_abandon_armed`](DualSimplex::dse_abandon_armed) they are the **input to a decision** —
    /// algorithm-essential state, which the instrumentation rule explicitly exempts, maintained in a
    /// plain release build exactly like `chuzr_set_enabled`'s candidate set. With neither, `cfg!`
    /// folds to `false` and what remains is a single never-taken branch on a flag that is `false`
    /// for the entire solve.
    ///
    /// Maintenance stops the moment the switch latches: there is no further decision to feed, and
    /// `τ` is no longer being formed for its numerator to describe.
    #[inline]
    pub(super) fn dse_cost_sensor_live(&self) -> bool {
        cfg!(feature = "stats")
            || (self.dual.dse_abandon_armed && !self.dual.dse_abandoned)
            || (self.dual.reopt_tau_guard_armed && !self.dual.reopt_tau_guard_tripped)
    }

    /// **The warm child's τ-cost guard** (`Options::reopt_tau_guard`) — asked once per pivot on a
    /// child the handle dispatched on its parent's inherited steepest-edge weights, at the same
    /// point the abandonment switch is asked.
    ///
    /// The criterion is the abandonment switch's: an evaluated pivot is costly on the field's ratio
    /// term or our absolute term ([`dse_cost_observe_iteration`](Self::dse_cost_observe_iteration)),
    /// and the guard trips once more than [`DSE_ABANDON_COSTLY_FRACTION`] of the evaluated pivots
    /// have been costly. What differs is the precondition. The switch waits `0.1·(n+m)` pivots
    /// because a cold solve's densities take that long to mean anything; a warm child starts on a
    /// basis whose τ density is a property of the vertex it inherited, visible from its first
    /// pivots, and the guard exists to price that *before* the child has spent a dense solve on
    /// every pivot of a long re-solve. So it waits only for the sensor to settle —
    /// [`reopt_tau_guard_min_pivots`](DualSimplex::reopt_tau_guard_min_pivots) evaluated pivots.
    ///
    /// The delivery is not the switch's either. Entering a reference-framework pricer mid-solve
    /// was measured and refused (a framework frozen against a basis another rule chose churns);
    /// the guard instead stops the child, and the handle re-enters the same node from the
    /// parent's basis on a fresh Devex framework — the sound shape ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) uses in the other
    /// direction. The pivots spent before the trip are the discovery's price, bounded by the
    /// settle plus however long the fraction takes to clear the bar.
    pub(super) fn reopt_tau_guard_check(&mut self) {
        let eval = self.dual.dse_cost_eval_iters;
        if eval < self.dual.reopt_tau_guard_min_pivots.max(1) {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let costly_fraction = self.dual.dse_abandon_costly_iters as f64 / eval as f64;
        if costly_fraction <= DSE_ABANDON_COSTLY_FRACTION {
            return;
        }
        self.dual.reopt_tau_guard_tripped = true;
    }

    /// The same symmetric EWMA HiGHS uses for its own result-density tracking, at
    /// a running-average multiplier of `0.05`.
    ///
    /// Deliberately **not** our [`observe_density`] rule, which ramps up fast (`0.5·(d+obs)` when
    /// rising) because it drives a *routing* decision that must react within a pivot or two. This
    /// sensor exists to evaluate HiGHS's own affordability criterion on our solves, and a different
    /// smoothing would not be the same test.
    pub(super) fn dse_cost_ewma(prev: f64, support: usize, m: usize) -> f64 {
        if m == 0 {
            return prev;
        }
        const K_RUNNING_AVERAGE_MULTIPLIER: f64 = 0.05;
        let obs = support as f64 / m as f64;
        (1.0 - K_RUNNING_AVERAGE_MULTIPLIER) * prev + K_RUNNING_AVERAGE_MULTIPLIER * obs
    }

    /// Evaluate the affordability criterion for this iteration and accumulate the
    /// two costly counts. Accounting only — the decision itself is
    /// [`dse_abandon_check`](Self::dse_abandon_check), once the counts have had time to mean
    /// something.
    ///
    /// **Two criteria are counted, deliberately.**
    /// [`dse_cost_costly_iters`](DualSimplex::dse_cost_costly_iters) stays the ratio-only test so
    /// its readings remain comparable over time;
    /// [`dse_abandon_costly_iters`](DualSimplex::dse_abandon_costly_iters) is the one the switch
    /// reads, and it fires on **either** the ratio term or an **absolute** term. The absolute term
    /// is not a refinement — it is a correction: a ratio asks "is this disproportionate?" and can
    /// never ask "is this expensive?", so on a uniformly dense model the ratio stays low while
    /// dropping DSE would be much faster.
    ///
    /// **The denominator is the max of the pivotal-row, entering-column and PRICE-row densities.**
    /// Without the PRICE term, a wide-row model whose ρ and entering column are hyper-sparse while
    /// every projection touches hundreds of columns reads as having a costly τ solve when it does
    /// not. The three densities are compared directly, each over its own vector's length.
    // **Two criteria are counted, deliberately.**
    // [`dse_cost_costly_iters`](DualSimplex::dse_cost_costly_iters) stays HiGHS's ratio-only test so
    // its readings remain comparable with the 2026-08-11 sensor table;
    // [`dse_abandon_costly_iters`](DualSimplex::dse_abandon_costly_iters) is the one the switch
    // reads, and it fires on **either** the ratio term or an **absolute** term. The absolute term is
    // not a refinement — it is a correction:
    // the ratio alone was measured scoring fastxgemm at 3.5 against a bar of 1000 while dropping
    // DSE there wins 2.02×, because a ratio asks "is this disproportionate?" and can never ask "is
    // this expensive?".
    //
    // **The denominator is HiGHS's whole one**: the max of the pivotal-row, entering-column and
    // PRICE-row densities. The PRICE term was omitted until the warm child's τ-cost guard read
    // the two-term ratio on `neos-4413714-turia` — a wide-row model whose ρ and entering column
    // are hyper-sparse while every projection touches hundreds of columns — and declared a τ
    // solve costly that priced the whole dive at a third of Devex's wall. HiGHS compares the
    // three densities directly, each over its own vector's length, and so does this.
    pub(super) fn dse_cost_observe_iteration(&mut self) {
        let denom = self
            .dual
            .dse_cost_ep_density
            .max(self.dual.dse_cost_aq_density)
            .max(self.dual.dse_cost_ap_density);
        if denom <= 0.0 {
            return; // not yet seeded — HiGHS also skips the test when its denominator is 0
        }
        let tau = self.dual.dse_cost_tau_density;
        let ratio = tau / denom;
        let measure = ratio * ratio;
        self.dual.dse_cost_eval_iters += 1;
        if measure > self.dual.dse_cost_measure_max {
            self.dual.dse_cost_measure_max = measure;
        }
        // HiGHS's criterion, kept intact as the comparability baseline.
        let ratio_costly = measure > DSE_ABANDON_MEASURE_LIMIT && tau > DSE_ABANDON_MIN_TAU_DENSITY;
        if ratio_costly {
            self.dual.dse_cost_costly_iters += 1;
        }
        // Ours: the ratio term OR the absolute term. `tau · m` is the τ solve's own support in
        // absolute units — how many entries the optional solve touches per pivot, independent of
        // how dense the unavoidable solves happen to be.
        #[allow(clippy::cast_precision_loss)]
        let absolute_costly = tau > DSE_ABANDON_ABS_MIN_TAU_DENSITY
            && tau * self.core.m as f64 > DSE_ABANDON_ABS_MIN_TAU_SUPPORT;
        if ratio_costly || absolute_costly {
            self.dual.dse_abandon_costly_iters += 1;
        }
    }

    /// **the DSE→Devex abandonment switch** — HiGHS's DSE-to-Devex switch, asked once per
    /// pivot while the arm is up and the latch is still open.
    ///
    /// Fires when the cost criterion has been **sustained**, not merely met: more than
    /// [`DSE_ABANDON_COSTLY_FRACTION`] of the evaluated iterations costly, after at least
    /// [`DSE_ABANDON_MIN_ITER_FRACTION`]`·(n+m)` pivots. Both guards are HiGHS's and both matter —
    /// the fraction stops a momentary dense patch from abandoning a pricer for a whole solve, the
    /// iteration precondition stops a switch being taken off two EWMA samples.
    ///
    /// **Entering Devex cleanly is part of the mechanism, not tidiness.** A fresh reference
    /// framework is initialised here — reference set from the *current* basics, every weight back
    /// to `1` — so the new pricer starts from its own well-defined state rather than inheriting a
    /// vector of steepest-edge norms that mean nothing to it. Switching pricing policy mid-solve
    /// while keeping the old weights leaves them in a regime neither policy is adapted to, which
    /// can cost far more than the switch saves.
    ///
    /// One-way by construction: see [`dse_abandoned`](DualSimplex::dse_abandoned).
    // **Entering Devex cleanly is part of the mechanism, not tidiness.** A fresh reference framework
    // is initialised here — reference set from the *current* basics, every weight back to `1` — so
    // the new pricer starts from its own well-defined state rather than inheriting a vector of
    // steepest-edge norms that mean nothing to it.
    // A measurement shows what the other choice costs: suppressing the DSE recompute *mid-solve*
    // turned a 0.847 win into a 7.50× loss precisely because the switch left the weights in a
    // regime neither policy was adapted to. That refused lever had **no** clean entry available —
    // it dropped a maintenance policy and kept riding the same rotted vector. This one hands the
    // next pivot a framework built from scratch, which is the condition that learning names as the
    // way the class might still be viable.
    pub(super) fn dse_abandon_check(&mut self) {
        #[allow(clippy::cast_precision_loss)]
        let iters = self.core.iters as f64;
        #[allow(clippy::cast_precision_loss)]
        let ntot = self.core.ntot as f64;
        if iters <= DSE_ABANDON_MIN_ITER_FRACTION * ntot {
            return;
        }
        let eval = self.dual.dse_cost_eval_iters;
        if eval == 0 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let costly_fraction = self.dual.dse_abandon_costly_iters as f64 / eval as f64;
        if costly_fraction <= DSE_ABANDON_COSTLY_FRACTION {
            return;
        }
        self.dual.dse_abandoned = true;
        self.dual.dse_abandon_iter = self.core.iters;
        self.devex_initialise_framework();
    }

    /// DSE step 2 (the recurrence): update the reference weights after a pivot
    /// with leaving row `p`, entering-column FTRAN image `col = â_q = B⁻¹a_q` (so `α_p = col[p]` is the
    /// pivot), and whether a refactorize fired since `τ` was formed. The leaving weight `w[p]` going in
    /// is already CHUZR-validated against the exact `ρᵀρ` (see [`dse_update`](Self::dse_update)).
    ///
    /// The rank-1 Forrest–Goldfarb sweep over the rows where `â_q` is nonzero:
    /// ```text
    /// γ_new  = w[p] / α_p²;   Kai = −2 / α_p
    /// for i ≠ p with α_i ≠ 0:  w[i] += α_i·(γ_new·α_i + Kai·τ[i]);  w[i] = max(DSE_MIN_WEIGHT, w[i])
    /// w[p] = max(γ_new, DSE_MIN_WEIGHT)       # the NEW row-p weight (new-basis ‖B̄⁻ᵀe_p‖²)
    /// ```
    /// `τ = B⁻¹ρ` was cached in `dse_tau` by the capture.
    ///
    /// **Input weight is the exact `ρᵀρ`
    /// (ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence)).** Under the
    /// default `exact_on_accept`,
    /// [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated) overwrites the
    /// leaving row's `w[p]` with the exact norm from its own BTRAN before returning — on accept and
    /// reject alike — so `γ_new = w[p]/α_p²` is formed from the exact value every pivot and the
    /// recurrence's only error input is the round-off in `τ` and `α`. (Under
    /// `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false` the value is written back
    /// only on a reject, and an accepted approximation — bounded from below by the 0.25 test,
    /// unbounded above — is consumed as-is and propagated to every touched row.) Either way there
    /// is no post-pivot check and no failure counting here: the only weight validation is at
    /// selection time.
    ///
    /// **Refactorize guard:** a refactorize rebuilds the *factorization* of the **same** basis `B`, so
    /// `τ` (formed from `ρ` against the pre-refactorize factor) is the same vector mathematically — but
    /// it came from a *drifted* factor (drift is why the refactorize fired), so it may be inaccurate.
    /// Rather than feed a possibly-noisy `τ` into the rank-1 sweep over **all** rows, skip the sweep and
    /// set only the pivotal row's new weight `w[p] = w[p] / α_p²` (the same `γ_new` the sweep would have
    /// produced for row `p`). The other rows keep their last good weights — the next time any of them is
    /// a leaving candidate, CHUZR re-validates it against the exact norm anyway.
    // **Input weight is the exact `ρᵀρ` (ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence)).** Under the carry's `exact_on_accept`,
    // [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated) overwrites the leaving
    // row's `w[p]` with the exact norm from its own BTRAN before returning — on accept and reject
    // alike, the same write HiGHS makes in its own row-choice step — so `γ_new = w[p]/α_p²` is formed from the exact value every
    // pivot and the recurrence's only error input is the round-off in `τ` and `α`. (Under
    // `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false` the pre-flip behaviour returns: the value is written back only on
    // a reject, and an accepted approximation — bounded from below by the 0.25 test, unbounded
    // above — is consumed as-is and propagated to every touched row.) Either way there is no
    // post-pivot honest check and no failure counting here: the only weight validation is at
    // selection time.
    pub(super) fn dse_update(&mut self, p: usize, col: &[f64], refactorized: bool) {
        // `col` is â_q = B⁻¹a_q — the same entering-column solve HiGHS tracks as its own other
        // denominator term (work pivoting performs anyway). The support count is an O(m) scan, so
        // the SCAN sits inside the predicate — not merely the accumulate. With `stats` off and the
        // arm down, `cfg!` folds to `false` and what is left is one never-taken branch on a flag
        // that is `false` for the whole solve; with the arm up the scan is the price of the
        // decision, paid only until the switch latches (and, on an instance that never fires, the
        // honest cost of having asked).
        //
        // The exact `!= 0.0` count is kept rather than `col_support.len()` even where a support is
        // armed: the support is a superset, and swapping it in would silently change what the
        // 2026-08-11 sensor readings mean.
        if self.dse_cost_sensor_live() {
            let support = col.iter().filter(|&&v| v != 0.0).count();
            self.dual.dse_cost_aq_density =
                Self::dse_cost_ewma(self.dual.dse_cost_aq_density, support, self.core.m);
            // All three terms are now current for this pivot, so evaluate the criterion here rather
            // than at an arbitrary point in the loop.
            self.dse_cost_observe_iteration();
        }
        let alpha_p = col.iget(p);
        let w_p_in = self.dual.dse_weight.iget(p); // already CHUZR-validated against the exact ρᵀρ
        // A near-zero pivot would have refactorized in `apply_step`; guard anyway so the recurrence is
        // always well-posed.
        if refactorized || alpha_p == 0.0 {
            let gamma_new = if alpha_p == 0.0 {
                w_p_in
            } else {
                w_p_in / (alpha_p * alpha_p)
            };
            self.dual.dse_weight.iset(p, gamma_new.max(DSE_MIN_WEIGHT));
            return;
        }

        let gamma_new = w_p_in / (alpha_p * alpha_p);
        let kai = -2.0 / alpha_p;

        // **Visit the support, not `0..m`.** Each row's update below is INDEPENDENT (`w[i]`
        // reads only `alpha_i`, `tau[i]`, `w[i]`), so there is no accumulator and no reassociation:
        // visiting the same rows in a different order is **bit-identical**. The carry scanned all
        // `m` and tested `alpha_i == 0.0` — skipping the body but not the scan, which is the whole
        // 2.8-40x gap against HiGHS's own per-pivot weight update. Measured: 80bau3b touches
        // 2021 entries for 33 updates. Falls back to the scan whenever no support is armed.
        let use_support = self.core.opts.dse_sweep_sparse && self.core.col_support_valid;
        // the sweep walks the entering column: its support when one is armed, every row else.
        let swept = if use_support {
            self.core.col_support.len()
        } else {
            col.len()
        };
        self.core.charge(swept);
        if use_support {
            let support = std::mem::take(&mut self.core.col_support);
            #[cfg(feature = "iter-profile")]
            {
                self.dual.dse_sweep_sparse_hits += 1;
                self.dual.dse_sweep_visited += support.len() as u64;
                self.dual.dse_sweep_scanned += col.len() as u64;
            }
            for &iu in &support {
                let i = iu as usize;
                let alpha_i = col.iget(i);
                if alpha_i == 0.0 || i == p {
                    continue;
                }
                let w = self.dual.dse_weight.iget(i)
                    + alpha_i * kai * self.dual.dse_tau.values.iget(i)
                    + gamma_new * alpha_i * alpha_i;
                self.dual.dse_weight.iset(i, w.max(DSE_MIN_WEIGHT));
                if self.dual.chuzr_list_enabled {
                    self.chuzr_touch_row(i);
                }
            }
            // A support that MISSED a nonzero would silently skip a weight update and corrupt
            // pricing — cheap to rule out where it costs nothing.
            #[cfg(debug_assertions)]
            {
                let mut seen = vec![false; col.len()];
                for &iu in &support {
                    seen[iu as usize] = true;
                }
                for (i, &a) in col.iter().enumerate() {
                    debug_assert!(
                        a == 0.0 || i == p || seen[i],
                        ": row {i} is nonzero in the entering column but absent from the \
                         armed support — the sweep would skip its weight update"
                    );
                }
            }
            self.core.col_support = support;
            self.dual.dse_weight.iset(p, gamma_new.max(DSE_MIN_WEIGHT));
            return;
        }

        // `dse_tau.values` is dense-readable (0 off τ's support); read per row rather than
        // through a borrow held across the loop, which the list arm's touch below would collide with.
        for (i, &alpha_i) in col.iter().enumerate() {
            if alpha_i == 0.0 || i == p {
                continue; // p is set below; skip dead rows (hyper-sparse-friendly)
            }
            // The Forrest–Goldfarb additive update `β̄ᵢ = wᵢ − 2(αᵢ/αₚ)τᵢ + (αᵢ/αₚ)²·wₚ`, floored at the
            // hard minimum — exactly HiGHS's own update (floor-only, no max-cap and
            // no `(αᵢ/αₚ)²·wₚ` lower-bound clamp). The quadratic term `gamma_new·αᵢ²` IS a valid
            // same-basis lower bound in exact arithmetic, but clamping *up to* it (the
            // "beyond HiGHS" clamp) is **actively harmful**: when the pivot `αₚ` is tiny,
            // `γ_new = wₚ/αₚ²` is enormous, so the clamp forces *every* touched row up to an
            // enormous value → the weight vector overflows to `+inf` within a few iterations, those
            // rows score `viol²/∞ = 0`, go invisible to CHUZR, and the dual stalls (greenbea). The
            // intended tiny-pivot guard is the CHUZR accept-reject (`DSE_ACCEPT_RATIO`, already
            // present), which recomputes the leaving-row weight exactly and re-chooses — not a
            // per-row clamp.
            let w = self.dual.dse_weight.iget(i)
                + alpha_i * kai * self.dual.dse_tau.values.iget(i)
                + gamma_new * alpha_i * alpha_i;
            self.dual.dse_weight.iset(i, w.max(DSE_MIN_WEIGHT));
            if self.dual.chuzr_list_enabled {
                self.chuzr_touch_row(i);
            }
        }
        // The new row-p weight is the new-basis norm γ_new (NOT exact_wp — that was the old basis).
        self.dual.dse_weight.iset(p, gamma_new.max(DSE_MIN_WEIGHT));
    }

    /// **DSE weight-rot guard — exact whole-vector recompute.** Refresh every reference edge weight
    /// to its **exact** value `wᵢ = ‖B⁻ᵀeᵢ‖²` (one unit-`eᵢ` BTRAN per row), discarding the round-off the
    /// [`dse_update`](Self::dse_update) Forrest–Goldfarb recurrence accumulates across a long pivot chain.
    /// This is the missing complement to the lazy per-row CHUZR write-back ([`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated)):
    /// the write-back fixes only the *chosen* row, so when **many** rows have rotted at once the CHUZR
    /// storms (re-choosing ~20×/iter on `greenbea`) — a full refresh resets the rot so subsequent CHUZRs
    /// stop storming. **Expensive (m BTRANs) — fire rarely**, on a divergence trigger, so
    /// the amortized cost is well below the storm it removes. No-op under Dantzig (`dse_weight` empty).
    ///
    /// Returns `true` iff the blocked B⁻ᵀ kernel serviced the refresh
    /// (`lp.simplex.method.dual.pricing.steepest.recompute_batched`); the per-row path (and the
    /// Dantzig no-op) return `false`. The caller folds this into
    /// [`dse_batched_recomputes`](DualSimplex::dse_batched_recomputes), because the event counter
    /// [`dse_recomputes`](DualSimplex::dse_recomputes) bumps for either kernel and so cannot tell
    /// the batched path apart.
    // Returns `true` iff the blocked B⁻ᵀ kernel serviced the refresh (`lp.simplex.method.dual.pricing.steepest.recompute_batched`);
    // the per-row carry path (and the Dantzig no-op) return `false`. This is the discriminating firing
    // observable the caller folds into [`dse_batched_recomputes`](DualSimplex::dse_batched_recomputes) — the
    // event counter [`dse_recomputes`](DualSimplex::dse_recomputes) bumps for either kernel, so it cannot tell
    // the batched path apart (it is a vacuous non-vacuity signal for this lever).
    pub(super) fn recompute_dse_weights(&mut self) -> bool {
        // exact `‖B⁻ᵀeᵢ‖²` is only the right answer when the weights are meant to BE that norm.
        // Devex weights are reference-framework bounds, so overwriting them with edge norms would not
        // repair them — it would silently switch pricers mid-solve. That applies to an ABANDONED
        // steepest-edge arm exactly as it does to the Devex pricer proper: after the latch the vector
        // holds Devex weights whatever the pricer's capabilities say. Capability first, so every
        // non-DSE pricer leaves on the first test.
        if !self.dual.caps.steepest_edge
            || self.dual.dse_weight.is_empty()
            || self.dual.dse_abandoned
        {
            return false;
        }
        // Every weight is about to be rewritten: the merit-cutoff CHUZR list, if armed, rebuilds
        // at its next choice (a per-pivot update only touches rows the fold also notes).
        self.dual.note_weights_rewritten();
        // when the batched routing is armed, refresh every exact weight through one blocked
        // B⁻ᵀ row-norms pass (the factor streamed once per tile) instead of the m sequential
        // single-RHS BTRANs below. The kernel writes the raw ‖ρ‖²; apply the floor here, matching
        // the per-row path. Default off → returns false → the carry loop runs unchanged.
        if self
            .core
            .basis_fact
            .btran_row_norms(&mut self.dual.dse_weight)
        {
            for w in self.dual.dse_weight.iter_mut() {
                *w = w.max(DSE_MIN_WEIGHT);
            }
            return true;
        }
        // rot-breadth census: the recompute pays every exact weight anyway, so the per-row
        // cheap-vs-exact ratio histogram is free here — it discriminates NARROW rot (a few rows;
        // a single-row repair would suffice) from BROAD rot (the full refresh is justified).
        #[cfg(feature = "dse-trip-probe")]
        let (mut gt2, mut gt9, mut gt100, mut gt1e4, mut maxr, mut at_floor) =
            (0usize, 0usize, 0usize, 0usize, 1.0f64, 0usize);
        for i in 0..self.core.m {
            let exact = self.core.btran_leaving_row(i);
            #[cfg(feature = "dse-trip-probe")]
            {
                let cheap = self.dual.dse_weight[i];
                if cheap <= DSE_MIN_WEIGHT {
                    at_floor += 1;
                }
                if cheap > 0.0 && exact > 0.0 {
                    let r = (cheap / exact).max(exact / cheap);
                    if r > 2.0 {
                        gt2 += 1;
                    }
                    if r > 9.0 {
                        gt9 += 1;
                    }
                    if r > 100.0 {
                        gt100 += 1;
                    }
                    if r > 1e4 {
                        gt1e4 += 1;
                    }
                    maxr = maxr.max(r);
                }
            }
            self.dual.dse_weight.iset(i, exact.max(DSE_MIN_WEIGHT));
        }
        #[cfg(feature = "dse-trip-probe")]
        eprintln!(
            "dse-trip-probe recompute@iter {}: rot rows >2 {gt2} >9 {gt9} >100 {gt100} >1e4 {gt1e4} max {maxr:.3e} at-floor {at_floor} (m {})",
            self.core.iters, self.core.m
        );
        // Reached only via the per-row carry loop above (the batched path returned early).
        false
    }

    /// **positive-edge — deterministic random weight `ρ_j ∈ [−`[`POSITIVE_EDGE_RHO_SCALE`]`,
    /// +`[`POSITIVE_EDGE_RHO_SCALE`]`]`** for a dual-degenerate column `j`, seeded by
    /// [`POSITIVE_EDGE_SEED`] (ADR 0003 (Benchmark harness orchestration) — no wall-clock randomness). A SplitMix64 finalizer on
    /// `PE_SEED ⊕ j` mapped to `(−1, 1)` then scaled — a pure function of `j`, so the random aggregate
    /// is reproducible across runs and never aliases the perturbation stream.
    fn positive_edge_rho(j: usize) -> f64 {
        let h = column_hash(j ^ (POSITIVE_EDGE_SEED as usize));
        // 53-bit mantissa → [0,1) → (−1,1), then scale. An exact 0 merely drops one column from the
        // random combination, which the probabilistic guarantee tolerates.
        let unit = ((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        unit * POSITIVE_EDGE_RHO_SCALE
    }

    /// **positive-edge — rebuild the per-row compatibility partition**, following the dual
    /// positive-edge rule of Omer, Towhidi & Soumis (2015):
    ///
    /// 1. **Dual-degenerate set** `D = {nonbasic j : |d̄_j| ≤ `[`POSITIVE_EDGE_EPS_DEGEN`]`}` (the
    ///    nonbasic columns whose near-zero reduced cost makes their dual step degenerate). Basic columns
    ///    are excluded — their maintained `d̄` is pinned to 0 but they are not where dual degeneracy lives.
    /// 2. **Random aggregate** `wDual = Σ_{j∈D} ρ_j·A_j` — each degenerate column's **structural** column
    ///    (`self.core.col_csc.col(j)`; a logical/slack is its `(i, −1)` unit) scaled by the seeded
    ///    [`positive_edge_rho`](Self::positive_edge_rho) and summed into one row-space vector (`A_D·ρ`).
    /// 3. **One FTRAN** `wDual ← B⁻¹·wDual` — the *whole* per-refresh cost: a single triangular solve of
    ///    the aggregate, *not* a solve per candidate.
    /// 4. **Per-row flag** `compatible[i] = |wDual[i]| < `[`POSITIVE_EDGE_EPS_COMPAT`]. A true component
    ///    in the degenerate subspace gives a non-zero `wDual[i]` with probability 1 (a random `ρ` can't
    ///    cancel it), so near-zero ⇒ compatible: the classification is exact up to a measure-zero
    ///    false-positive set — *not* an edge-norm approximation (the caution does not apply).
    ///
    /// Called on the [`POSITIVE_EDGE_CADENCE`] cadence (and forced after a refactorize via
    /// [`positive_edge_next_refresh`](DualSimplex::positive_edge_next_refresh)) — *not* per pivot, so the one
    /// FTRAN amortizes. No-op (and unallocated) unless [`PositiveEdgeConfig::enabled`] is armed. Requires
    /// the maintained reduced costs to be valid (the dual loop ensures `dual_d_valid` before calling).
    pub(super) fn positive_edge_refresh(&mut self) {
        if self.dual.positive_edge_compatible.is_empty() {
            return; // not armed
        }
        // Every row's compatibility is about to be rewritten — a merit-side input of the
        // leaving-row choice, so the merit-cutoff CHUZR list (whose membership admits the
        // compatible band below its cutoff) rebuilds at its next choice.
        self.dual.note_weights_rewritten();
        // 1.+2. Aggregate the dual-degenerate nonbasic columns into the row-space vector A_D·ρ,
        // reusing the owned `positive_edge_agg` scratch (cleared, not reallocated each refresh).
        let mut agg = std::mem::take(&mut self.dual.positive_edge_agg);
        agg.iter_mut().for_each(|v| *v = 0.0);
        for j in 0..self.core.ntot {
            // D is over nonbasic, dual-degenerate columns only. (Basic columns carry a pinned d̄ = 0
            // and are not where dual degeneracy lives, so they must be excluded.)
            if !matches!(self.core.status.iget(j), VarStatus::Nonbasic(_))
                || self.dual.dual_d.iget(j).abs() > POSITIVE_EDGE_EPS_DEGEN
            {
                continue;
            }
            let rho = Self::positive_edge_rho(j);
            let (col_rows, col_vals) = self.core.col_csc.col(j);
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                *agg.iget_mut(row as usize) += rho * val;
            }
        }
        // 3. One FTRAN: wDual ← B⁻¹·(A_D·ρ), into the reused `positive_edge_w` result buffer.
        let mut wdual = std::mem::take(&mut self.dual.positive_edge_w);
        self.core
            .orchestrator
            .ftran(&*self.core.basis_fact, &agg, &mut wdual);
        // 4. Per-row compatibility flag from the FTRAN image.
        for (i, flag) in self.dual.positive_edge_compatible.iter_mut().enumerate() {
            *flag = wdual[i].abs() < POSITIVE_EDGE_EPS_COMPAT;
        }
        self.dual.positive_edge_w = wdual;
        self.dual.positive_edge_agg = agg;
    }

    /// **smart trigger — periodic-reset cadence (the rare backstop).** The maximum number of pivots
    /// between exact weight recomputes, `max(`[`DSE_RECOMPUTE_PERIOD_MIN`]`, m/`[`DSE_RECOMPUTE_PERIOD_DIVISOR`]`)`
    /// — a floor of `250` with a problem-relative `m/25` term. Set deliberately **above** the refactorize
    /// cadence (~`DEFAULT_ETA_BUDGET` pivots), so the refactorize-tied exact recompute (layer 3) is the
    /// de-facto periodic reset and this floor only fires on an unusually long stretch between rebuilds.
    /// Each recompute is `m` BTRANs, so the floor must stay rare — firing it every `25` pivots (the old
    /// value, a mistaken mapping of HiGHS's *cheap* Devex framework reset onto our *exact* m-BTRAN pass) made
    /// smart-wall-negative.
    pub(super) fn dse_recompute_period(&self) -> u64 {
        DSE_RECOMPUTE_PERIOD_MIN.max(self.core.m as u64 / DSE_RECOMPUTE_PERIOD_DIVISOR)
    }
}
