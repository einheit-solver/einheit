//! **Dual Devex reference-framework weights** — the leaving-row rule that scores like
//! steepest-edge but pays for none of steepest-edge's exactness.
//!
//! Selected by [`EdgeWeightMode::DualDevex`], carried as the [`DualDevex`](crate::dual_pricing::DualDevex)
//! type parameter, and **default-off**: everything here is behind the monomorphized
//! [`DualPricer::USES_DEVEX`] const, so a Dantzig or steepest-edge build compiles it out entirely.
//!
//! ## What a Devex weight is
//!
//! Steepest-edge scores `Δᵢ²/wᵢ` with `wᵢ ≈ ‖B⁻ᵀeᵢ‖²` — the *whole* edge norm, which is why keeping it
//! honest costs a `τ = B⁻¹ρ` FTRAN every pivot and an `m`-BTRAN pass whenever the recurrence rots.
//! Devex scores the same ratio, but `wᵢ` approximates the edge norm **restricted to a reference set**
//! `R` of variables, frozen when the framework is set up:
//!
//! ```text
//! wᵢ  ≈  ‖ (B⁻ᵀeᵢ) |_R ‖²        with  wᵢ = 1  for every i at framework setup
//! ```
//!
//! That restriction is what makes it free. The reference weight of the *next* basis is bounded below
//! by a quantity readable straight off the current pivot, so the update is a `max` over the entering
//! column's support — no solve, no correction pass, and no way for the weights to drift downward into
//! the "spuriously attractive row" failure the steepest-edge write-back exists to catch.
//!
//! ## The per-pivot recurrence
//!
//! With leaving row `p`, entering-column image `α = B⁻¹a_q`, and pivot `α_p`:
//!
//! ```text
//! ŵ_p = max(1, w_p^exact / α_p²)                     # the new basis' row-p weight
//! wᵢ  = max(wᵢ, ŵ_p · αᵢ²)   for every i ≠ p         # ride the entering column's support
//! w_p = ŵ_p
//! ```
//!
//! `w_p^exact` is the **exact** reference-framework weight of the pivotal row — `Σ_{j ∈ R, j nonbasic} α_pj²`
//! over the pivotal row the iteration already projected for its ratio test. Computing it costs one walk
//! of that row's support, and it is the only thing keeping the maintained weights anchored: the
//! recurrence itself is one-sided (`max` only ever raises a weight), so without an anchor the vector
//! would ratchet upward and go blind.
//!
//! ## Accuracy is restored by restarting, never by repairing
//!
//! The maintained `w_p` and the exact `w_p^exact` are compared every pivot. When they disagree by more
//! than [`DEVEX_MAX_WEIGHT_RATIO`] (squared, because the weights are squared quantities), or the
//! framework has simply run too long ([`devex_framework_iteration_bound`](Solver::devex_framework_iteration_bound)),
//! the whole framework restarts: `R` becomes the current basic set and every weight goes back to `1`.
//! This is the structural difference from steepest-edge, and the reason Devex is the destination a
//! DSE-affordability switch falls back to — there is no expensive repair path to fall back *into*.
//!
//! ## Where we deviate from HiGHS, and why
//!
//! This implements the Devex pricing framework (Harris 1973), taking the same approach HiGHS
//! does; the constants below match the ones HiGHS uses. Two deliberate departures:
//!
//! - **No framework restart at a from-scratch refactorize.** HiGHS reinitialises the framework inside
//!   its `rebuild()`, i.e. on every INVERT. A refactorize rebuilds the factorization of the *same*
//!   basis, so the reference weights still describe it exactly — unlike the steepest-edge recurrence,
//!   nothing here consumed a solve result that a drifted factor could have poisoned. We restart only
//!   where the **basis itself** changes outside a pivot (the rank-repair path, beside the steepest-edge
//!   unit reset) and where the accuracy bound fires. This keeps
//!   [`devex_resets`](DualSimplex::devex_resets) a reading of *weight* churn rather than of the
//!   refactorize cadence.
//! - **The restart happens at the end of the pivot that detected it**, not at the top of the next
//!   iteration. Same resulting framework — the reference set is the post-pivot basic set either way —
//!   with no flag carried across the loop boundary.

use super::*;
use crate::unchecked::IndexUnchecked;

/// **Devex framework accuracy bound** (HiGHS its Devex accuracy bound).
/// The maintained pivotal weight and its exact reference-framework value may disagree by up to this
/// factor before the framework is declared stale and restarted. Weights are squared quantities, so
/// the comparison uses the **square** of this bound — a 3× error in the edge length, 9× in the weight.
const DEVEX_MAX_WEIGHT_RATIO: f64 = 3.0;

/// **Devex framework age bound, absolute floor** — the same floor HiGHS holds its own Devex
/// framework to. A framework always gets at least this many pivots before age alone can
/// restart it, so a small model is not restarting continuously.
const DEVEX_MIN_FRAMEWORK_ITERS: u64 = 25;

/// **Devex framework age bound, relative to the row count** — the same bound HiGHS holds its own
/// Devex framework to: `m / 1e-2`, i.e. `100·m` pivots. At any realistic `m` this is far
/// out of reach, which is the point — HiGHS's live restart trigger is the accuracy ratio above, and the
/// age bound is a backstop for degenerate cases where the ratio never fires. Kept at HiGHS's value so
/// the two triggers stay in the same relation HiGHS holds them in.
const DEVEX_RLV_FRAMEWORK_ITERS: f64 = 1e-2;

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
    /// **** whether *this* pivot is priced by the Devex reference framework.
    ///
    /// Two ways in, and the second is why this is a method rather than a bare const. The
    /// [`DualDevex`](crate::dual_pricing::DualDevex) pricer is Devex for the whole solve. A
    /// [`DualSteepestEdge`](crate::dual_pricing::DualSteepestEdge) solve becomes Devex the moment the
    /// affordability switch latches (`dse_abandon_check`), because the destination of that switch is
    /// this recurrence — so the steepest-edge monomorphization carries the Devex arm too, reached
    /// through a runtime flag that is `false` for every solve where the switch is not armed.
    ///
    /// The Dantzig arm folds both terms to `false` and compiles all of it out.
    #[inline]
    pub(super) fn devex_pricing_active(&self) -> bool {
        DP::USES_DEVEX || (DP::USES_STEEPEST_EDGE && self.dual.dse_abandoned)
    }

    /// Set up a fresh Devex framework: the reference set becomes the **current** basic variables and
    /// every row weight returns to `1`. `O(ntot + m)`, and rare by construction — see the module docs
    /// for when it fires.
    ///
    /// The reference vector doubles as the "framework exists" flag: it is empty before the first setup
    /// and cleared (capacity kept, so no reallocation) by callers that need the next pivot to rebuild
    /// against a basis they just changed.
    pub(super) fn devex_initialise_framework(&mut self) {
        let ntot = self.core.ntot;
        self.dual.devex_reference.clear();
        self.dual.devex_reference.resize(ntot, false);
        for j in 0..ntot {
            self.dual
                .devex_reference
                .iset(j, matches!(self.core.status[j], VarStatus::Basic));
        }
        self.dual.dse_weight.iter_mut().for_each(|w| *w = 1.0);
        self.dual.note_weights_rewritten();
        self.dual.devex_framework_iters = 0;
    }

    /// How many pivots a framework may run before age alone restarts it — `max(25, 100·m)`, HiGHS's
    /// `i_te`.
    fn devex_framework_iteration_bound(&self) -> u64 {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation
        )]
        let relative = (self.core.m as f64 / DEVEX_RLV_FRAMEWORK_ITERS) as u64;
        relative.max(DEVEX_MIN_FRAMEWORK_ITERS)
    }

    /// Compute the **exact** reference-framework weight of the pivotal row and stash it for
    /// [`devex_update`](Self::devex_update) — HiGHS's its Devex weight computation.
    ///
    /// Must be called **before** the pivot is applied: the sum runs over the *currently* nonbasic
    /// entries of the pivotal row, and the basis swap changes which those are. Reads the pivotal row
    /// out of `alpha_buf`, where the projection left it, so it costs one walk of that row's support and
    /// no solve.
    ///
    /// The sparse projection path already omits basic columns, so walking `alpha_touched` needs
    /// no status test; the dense path computes every column and applies the same test HiGHS's
    /// own nonbasic-flag guard does. Floored at `1` exactly as HiGHS floors its own weight: a row
    /// with no reference-set support would otherwise score `Δ²/0`.
    pub(super) fn devex_capture_pivotal_weight(&mut self) {
        if self.dual.devex_reference.is_empty() {
            self.devex_initialise_framework();
        }
        // `alpha_buf` is read-only here; move it out so the `self.dual`/`self.core` reads below do not
        // alias a borrow of it, then move it straight back (a `Vec` move each way, no copy).
        let alpha = std::mem::take(&mut self.core.alpha_buf);
        let mut sum = 0.0;
        if self.core.alpha_dense {
            for (j, &a) in alpha.iter().enumerate() {
                if a == 0.0 || matches!(self.core.status[j], VarStatus::Basic) {
                    continue;
                }
                if self.dual.devex_reference.iget(j) {
                    sum += a * a;
                }
            }
        } else {
            for &ju in &self.core.alpha_touched {
                let j = ju as usize;
                if self.dual.devex_reference.iget(j) {
                    let a = alpha.iget(j);
                    sum += a * a;
                }
            }
            // The support walk is only correct while `alpha_touched` holds EVERY nonbasic nonzero of
            // the pivotal row. It does today (omits basic columns, never nonbasic ones, and
            // keeps the list ascending in `j`), but a projection change that dropped or
            // reordered entries would silently shrink this sum — and a too-small exact weight does
            // not fail loudly, it just makes the anchor wrong and the framework restart at the wrong
            // times. Recompute against the full sweep where it costs nothing. Bit-identical by
            // construction: both walks visit the same nonzeros in ascending `j`.
            #[cfg(debug_assertions)]
            {
                let mut full = 0.0;
                for (j, &a) in alpha.iter().enumerate() {
                    if a == 0.0 || matches!(self.core.status[j], VarStatus::Basic) {
                        continue;
                    }
                    if self.dual.devex_reference.iget(j) {
                        full += a * a;
                    }
                }
                debug_assert!(
                    full.to_bits() == sum.to_bits(),
                    ": the pivotal Devex weight over `alpha_touched` ({sum}) disagrees with the \
                     full pivot-row sweep ({full}) — the support is missing a nonbasic nonzero"
                );
            }
        }
        self.core.alpha_buf = alpha;
        self.dual.devex_pivotal_exact = sum.max(1.0);
    }

    /// The per-pivot Devex weight update — HiGHS's its Devex weight update plus the
    /// its framework-restart test staleness test, with leaving row `p` and entering-column image
    /// `col = B⁻¹a_q`. Consumes the exact pivotal weight
    /// [`devex_capture_pivotal_weight`](Self::devex_capture_pivotal_weight) took before the swap.
    ///
    /// No refactorize guard, unlike the steepest-edge recurrence: every input (`col`, the pivotal row)
    /// belongs to the pre-pivot basis and was produced by the factor the pivot itself used, so a
    /// rebuild firing inside `apply_step` leaves them exactly as valid as they were.
    pub(super) fn devex_update(&mut self, p: usize, col: &[f64]) {
        // Both are floored at 1, so the ratio is finite and the division well-posed.
        let exact = self.dual.devex_pivotal_exact;
        let updated = self.dual.dse_weight.iget(p);
        let staleness = (updated / exact).max(exact / updated);

        let alpha_p = col.iget(p);
        // A near-zero pivot would have refactorized in `apply_step`; guard anyway so the reference
        // weight of the new basis is always well-defined.
        let new_pivotal = if alpha_p == 0.0 {
            exact
        } else {
            exact / (alpha_p * alpha_p)
        }
        .max(1.0);

        // Ride the entering column's support when the solve returned one (its pattern). This is
        // exact, not an approximation: an `αᵢ` of zero contributes `max(wᵢ, 0) = wᵢ`, and each row's
        // update reads only its own `wᵢ` and `αᵢ`, so visiting fewer rows in any order is identical.
        if self.core.col_support_valid {
            let support = std::mem::take(&mut self.core.col_support);
            for &iu in &support {
                let i = iu as usize;
                let alpha_i = col.iget(i);
                let candidate = new_pivotal * alpha_i * alpha_i;
                if candidate > self.dual.dse_weight.iget(i) {
                    self.dual.dse_weight.iset(i, candidate);
                    if self.dual.chuzr_list_enabled {
                        self.chuzr_touch_row(i);
                    }
                }
            }
            self.core.col_support = support;
        } else {
            for (i, &alpha_i) in col.iter().enumerate() {
                let candidate = new_pivotal * alpha_i * alpha_i;
                if candidate > self.dual.dse_weight.iget(i) {
                    self.dual.dse_weight.iset(i, candidate);
                    if self.dual.chuzr_list_enabled {
                        self.chuzr_touch_row(i);
                    }
                }
            }
        }
        // Row `p` is set last and unconditionally — the sweep above may have raised it, but the new
        // basis' row-`p` weight is `new_pivotal`, not a bound on it.
        self.dual.dse_weight.iset(p, new_pivotal);

        self.dual.devex_iters += 1;
        self.dual.devex_framework_iters += 1;

        let stale = staleness > DEVEX_MAX_WEIGHT_RATIO * DEVEX_MAX_WEIGHT_RATIO
            || self.dual.devex_framework_iters > self.devex_framework_iteration_bound();
        if stale {
            self.devex_initialise_framework();
            self.dual.devex_resets += 1;
        }
    }
}
