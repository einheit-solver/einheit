//! The **dual simplex backend** — the dual driver's own components and state (Phase 4).
//!
//! [`DualSimplex`] is the half of a dual pivot that the [`SimplexCore`] deliberately does not know
//! about. Its three components — the leaving-row rule (the dual pricer: steepest edge by default),
//! the leaving step (the dual ratio test: the screened bound-flipping test by default) and the
//! route to dual feasibility (dual phase 1: the bound-flip phase 1 by default) — are resolved once
//! per solve into [`DualCaps`], the flags the loop reads.
//!
//! Alongside them sits the state those strategies maintain and nothing else reads: the steepest-edge
//! reference weights and their refresh schedule, the positive-edge compatibility partition, the
//! cost perturbation, the maintained reduced costs, the infeasibility-proof and
//! visited-basis taboos, and the bound-flip phase-1 bookkeeping.
//!
//! ## The core is borrowed, not owned
//!
//! The backend does **not** own its [`SimplexCore`]. A single solve can hand off between drivers
//! mid-flight — the bound-flip dual phase 1 finishes on a primal cleanup over the *same* basis —
//! so both backends must pivot against one shared core. Ownership would force a move (or a copy) of
//! the basis statement at every handoff; borrowing keeps the handoff free and keeps the invariant
//! obvious: there is exactly one basis, and the drivers take turns on it.
//!
//! ## This phase: state, not behaviour
//!
//! The dual driver's methods still live on `impl Solver` (`dual.rs`, `dual_ratio.rs`, `dse.rs`) and
//! reach this state through `self.dual`, so no floating-point operation moves and the split is
//! byte-identical by construction (refactor-gate).
// [`DualSimplex`] is the half of a dual pivot that the [`SimplexCore`] deliberately does not know
// about. Its three components — the leaving-row rule (the dual pricer: steepest edge for the
// carry), the leaving step (the dual ratio test: the screened bound-flipping test for the carry)
// and the route to dual feasibility (dual phase 1: the bound-flip phase 1 for the carry) — are
// resolved once per solve into [`DualCaps`], the flags the loop reads.

use super::*;

/// The dual driver's three pluggable strategies and the state they maintain — everything a dual
/// pivot needs that is not in the shared [`SimplexCore`]. See the [module docs](self).
pub(super) struct DualSimplex {
    /// The dual strategies' components for this solve, as the capability flags the loop reads
    /// ([`DualCaps`]): which edge weights the pricer keeps, whether the ratio test flips bounds and
    /// screens fixed nonbasics, and which phase 1 runs. Fixed for the solve.
    pub(super) caps: DualCaps,
    /// The dual pricer when it is not one of the loop's own: called through its interface once per
    /// choice and once per pivot. `None` for the loop's own pricers, which run inline.
    pub(super) pricer: Option<Box<dyn DualPricer>>,
    /// The view `pricer` chooses from, length `m` when it is set: each row's infeasibility past
    /// tolerance, `0.0` for a row that may not leave. Reused across choices.
    pub(super) pricer_view: Vec<f64>,
    /// `τ = B⁻¹ρ` for `pricer`, length `m` when it requests `τ`, empty otherwise.
    pub(super) pricer_tau: SparseVec,
    /// The accepted leaving row's exact `‖ρ‖²`, for `pricer`'s update.
    pub(super) pricer_rho_norm2: f64,
    /// Choices of `pricer` the loop replaced with the largest infeasibility because they named a
    /// row that may not leave, or none while one could.
    pub(super) pricer_fallbacks: u64,
    /// `pricer` is a warm-start handle's pricer carried from the previous solve, owed a
    /// [`resume`](crate::lp::DualPricer::resume) once the warm entry knows whether the basis is the one
    /// it left.
    pub(super) pricer_resume_pending: bool,
    /// Total DSE CHUZR **re-chooses** (the write-back-on-select rejections in
    /// [`dual_choose_leaving_validated`](Solver::dual_choose_leaving_validated)): each is one extra
    /// leaving-row BTRAN. Perf's found this is a per-pivot *storm* (≈83/iter on degen3 under DSE) —
    /// the real DSE per-pivot cost, separate from the degen3 *cycling* that perturbation fixes.
    /// Surfaced so can measure whether perturbation also tames the storm (rate ≤ 2/iter ⇒ DSE
    /// wall-positive) or only fixes the cycle (storm remains ⇒ DSE correct-but-not-winning). 0 off DSE.
    pub(super) dse_rechooses: u64,
    /// **DSE weight-rot guard** — how many exact whole-vector weight recomputes fired (each is `m`
    /// BTRANs). Driven by [`DseConfig::recompute_interval`] in the measurement probe; later by the
    /// divergence trigger. `0` unless the guard is armed. Diagnostics only — pairs with
    /// [`dse_rechooses`](Self::dse_rechooses) to show the storm-vs-refresh tradeoff.
    pub(super) dse_recomputes: u64,
    /// **batched-recompute firing counter** — of the [`dse_recomputes`](Self::dse_recomputes)
    /// above, how many were serviced by the blocked B⁻ᵀ row-norms kernel
    /// (`lp.simplex.method.dual.pricing.steepest.recompute`) rather than the `m`-BTRAN
    /// per-row path. Guard-only: `0` on the per-row path, `> 0` only when the batched path fired
    /// (`dse_recomputes` counts the event for either kernel, so it can't tell them apart).
    /// Decision-point state, kept in release like the other recompute counters.
    // **batched-recompute firing counter** — of the [`dse_recomputes`](Self::dse_recomputes)
    // above, how many were serviced by the blocked B⁻ᵀ row-norms kernel (`lp.simplex.method.dual.pricing.steepest.recompute`)
    // rather than the `m`-BTRAN per-row carry. Guard-only: `0` under the carry, `> 0` only when the
    // batched path fired — the *discriminating* non-vacuity observable for the same-optimum gate and
    // the Sprint ABBA (`dse_recomputes` counts the event for either kernel, so it can't tell them
    // apart). Decision-point state, kept in release like the other recompute counters.
    pub(super) dse_batched_recomputes: u64,
    /// **smart trigger** — the iteration index of the last exact weight recompute, for the
    /// periodic-reset layer (`iters - last_dse_recompute_iter ≥ period`). Reset on every recompute and on
    /// a fresh factorization. `0` unless [`DseConfig::smart_refresh`] is armed.
    pub(super) last_dse_recompute_iter: u64,
    /// **smart trigger** — the worst weight-divergence ratio `max(updated/exact, exact/updated)`
    /// observed at CHUZR *this pivot* (computed free from the accept-threshold's `exact` vs
    /// `updated`). The dual loop fires a recompute when this exceeds [`DSE_DIVERGENCE_RATIO_MAX`] —
    /// `∞` since ADR 0083 (the DSE divergence reset is removed: the field's weight schedule), so by
    /// default it never does; reset to `1.0` at the start of each CHUZR. `1.0` (no divergence)
    /// unless [`DseConfig::smart_refresh`] is armed.
    // **smart trigger** — the worst weight-divergence ratio `max(updated/exact, exact/updated)`
    // observed at CHUZR *this pivot* (computed free from the accept-threshold's `exact` vs `updated`).
    // The dual loop fires a recompute when this exceeds [`DSE_DIVERGENCE_RATIO_MAX`] — `∞` since
    // ADR 0083 (the DSE divergence reset is removed: the field's weight schedule), so under the carry it never does; reset to `1.0` at the start of each CHUZR. `1.0` (no divergence) unless [`DseConfig::smart_refresh`] is armed.
    pub(super) dse_max_divergence: f64,
    /// **per-role density instrumentation (measure-first).** How many DSE leaving-row validation
    /// BTRANs (`btran_leaving_row` in [`dual_choose_leaving_validated`](Solver::dual_choose_leaving_validated))
    /// fired across the solve — the unit-`e_p` storm role. Pairs with the two counters below to size
    /// how much of the DSE hyper-sparse-solve wall each solve role accounts for, before any routing change. `0` off DSE.
    /// Observation only — never changes the solve. Gated behind `#[cfg(feature = "stats")]`: the
    /// recording scan in [`dual_choose_leaving_validated`](Solver::dual_choose_leaving_validated) is pure
    /// measurement and ran every CHUZR once made dual+DSE the compiled default, so it compiles out
    /// of a default release build entirely.
    #[cfg(feature = "stats")]
    pub(super) validation_btran_count: u64,
    /// **router state (release — algorithm decision state, the `ftran_density` pattern).**
    /// EWMA of the BFRT walk's consumed-fraction (`consumed/total` per call): low ⇒ the lazy
    /// heap pays (the 96.6–98.5%-tail regime); high ⇒ the full sort pays (csched007's ~72%-
    /// consumed long-flip regime, where per-pop heap overhead loses to one bulk sort). Both arms
    /// produce the bit-identical order (differential-proven), so the router is answer-neutral —
    /// it only decides which arm pays less wall. Deterministic per run (fed by deterministic
    /// counts). Seed `0.0` ⇒ the heap arm until a dense-consumption regime declares itself.
    pub(super) bfrt_frac_ewma: std::cell::Cell<f64>,
    /// **BFRT prefix probe (feature `stats`).** Total eligible breakpoints collected across
    /// all BFRT calls — the denominator of the removable-sort-tail fraction (the full sort
    /// orders ALL of these; the walk consumes only a prefix). Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_bp_total: std::cell::Cell<u64>,
    /// Breakpoints actually consumed before the walk stopped (the prefix the sort
    /// genuinely needed, summed across calls). `total − consumed` is the sorted-but-unconsumed
    /// tail — the heap-form's prize. Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_bp_consumed: std::cell::Cell<u64>,
    /// BFRT calls that reached the sort (breakpoints non-empty). Measurement only.
    #[cfg(feature = "stats")]
    pub(super) bfrt_calls: std::cell::Cell<u64>,
    /// **fixed-nonbasic census (feature `stats`).** Collected breakpoints whose variable is
    /// **fixed** (`lo == hi`). A fixed variable cannot move, so it imposes no dual sign condition and
    /// the ratio it contributes bounds the step against a wall that is not there — HiGHS excludes the
    /// class outright via its fixed-variable exclusion. `bfrt_bp_fixed / bfrt_bp_total` is the **share**: the
    /// list-length cost of admitting them. Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_bp_fixed: std::cell::Cell<u64>,
    /// Nonbasics that passed the `|α| > feas` guard, i.e. the pivot row's usable nonbasic
    /// support — the denominator that is *not* `m`. Measurement only; compiles out.
    /// Of the fixed breakpoints, how many are **logicals** (`j >= n`), i.e. equality-row
    /// slacks. The remainder are fixed STRUCTURAL columns (`FX` bounds and presolve-propagated fixes),
    /// a second population the equality-row census does not see. Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_bp_fixed_logical: std::cell::Cell<u64>,
    /// Of the minimum-ratio wins by a fixed variable, how many were logicals.
    /// Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_fixed_won_logical: std::cell::Cell<u64>,
    #[cfg(feature = "stats")]
    pub(super) bfrt_scanned_total: std::cell::Cell<u64>,
    /// Of those, how many were fixed — the fixed **population** present in the pivot row,
    /// counted before the sign-eligibility filter. Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_scanned_fixed: std::cell::Cell<u64>,
    /// BFRT calls whose standard-test incumbent (the minimum-ratio pick) turned out to be a
    /// **fixed** variable — the **win rate**, and the number that actually matters. Share measures
    /// wasted list length; this measures whether the spurious wall genuinely shortened the dual step
    /// and changed which variable entered. The two can differ by orders of magnitude.
    /// Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_fixed_won: std::cell::Cell<u64>,
    /// **walk-skip probe (feature `stats`).** BFRT walks that stopped at the FIRST group because it
    /// held a non-boxed member — the class a pre-sort O(k) check could answer without the sort+walk
    /// (the predicate is order-independent, unlike the absorption sum). Compared against
    /// [`bfrt_g1_absorb`](Self::bfrt_g1_absorb) (first-group stop by absorption — NOT skippable
    /// byte-identically: the walk sums `Σ|α|·width` in sorted order) and
    /// [`bfrt_multi_group`](Self::bfrt_multi_group) (walked past group 1 or exhausted — the sort is
    /// genuinely needed). Measurement only; compiles out.
    // **walk-skip probe (feature `stats`).** BFRT walks that stopped at the FIRST group
    // because it held a non-boxed member — the class a pre-sort O(k) check could answer without
    // the sort+walk (the predicate is order-independent, unlike the absorption sum). Sizes the
    // walk-skip lever against [`bfrt_g1_absorb`](Self::bfrt_g1_absorb) (first-group stop by
    // absorption — NOT skippable byte-identically: the walk sums `Σ|α|·width` in sorted order)
    // and [`bfrt_multi_group`](Self::bfrt_multi_group) (walked past group 1 or exhausted — the
    // sort is genuinely needed). Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) bfrt_g1_nonboxed: std::cell::Cell<u64>,
    #[cfg(feature = "stats")]
    pub(super) bfrt_g1_absorb: std::cell::Cell<u64>,
    #[cfg(feature = "stats")]
    pub(super) bfrt_multi_group: std::cell::Cell<u64>,
    /// Running sum of the validation BTRAN **result support** (`rho_buf.index.len()`), so the
    /// mean result density is `validation_btran_support_sum / (validation_btran_count · m)`. Observation only.
    #[cfg(feature = "stats")]
    pub(super) validation_btran_support_sum: u64,
    /// How many validation BTRANs had a result density **below [`K_HYPER_BTRAN`]** — i.e. their
    /// `ρ=B⁻ᵀe_p` result is sparse enough to route hyper-sparse, yet the shared `btran_density`
    /// EWMA may be forcing them dense. A large sparse-routable fraction means a per-role estimator
    /// split would pay; near zero means ρ is genuinely dense. Observation only.
    // How many validation BTRANs had a result density **below [`K_HYPER_BTRAN`]** — i.e. their
    // `ρ=B⁻ᵀe_p` result is sparse enough to route hyper-sparse, yet the shared `btran_density` EWMA may
    // be forcing them dense. This is the lever-sizing number: a large fraction sparse-routable ⇒ the
    // per-role estimator split (step 2) is worth the math-gated pivot-order risk; near-zero ⇒ the
    // hard-tier ρ is genuinely dense and the lever is a no-op there. Observation only.
    #[cfg(feature = "stats")]
    pub(super) validation_btran_sparse_routable: u64,
    /// How many validation BTRANs the router actually sent down the **sparse** path.
    ///
    /// [`validation_btran_sparse_routable`](Self::validation_btran_sparse_routable) counts the ones
    /// whose result *could* have gone sparse; this counts the ones that *did*. Its own doc names the
    /// gap it cannot close — "sparse enough to route hyper-sparse, **yet** the shared `btran_density`
    /// EWMA **may** be forcing them dense" — and "may" is the whole unmeasured quantity. The
    /// difference `sparse_routable − routed_sparse` is the **misroute**, and it is the number that
    /// sizes the per-role estimator split: a routable share near 100 % buys nothing if the router
    /// already sends them sparse. Observation only.
    #[cfg(feature = "stats")]
    pub(super) validation_btran_routed_sparse: u64,
    /// **DSE-affordability sensor — the τ-FTRAN's OWN result density** (`row_DSE_density` in
    /// HiGHS's vocabulary), maintained on HiGHS's symmetric EWMA (a running-average multiplier of `0.05`)
    /// rather than our asymmetric [`observe_density`] rule, because the whole point is to evaluate
    /// *their* criterion on *our* solves and a different smoothing would not be the same test.
    ///
    /// Why it cannot be read off `ftran_density`: that estimator is **shared** between the τ solve
    /// (`dse_form_tau`) and the BFRT flip-fold solve, and blending them destroys the ratio the
    /// criterion is made of — if τ is dense and the other sparse, the shared average reports
    /// something in between and the signal is gone. This is the sensor a cost-based DSE→Devex
    /// abandonment switch needs — the same approach as HiGHS, which drops DSE pricing once DSE
    /// itself gets too expensive.
    ///
    /// **Not instrumentation when the arm is up.** These six fields were pure measurement
    /// while nothing read them. The abandonment switch reads them, so under
    /// [`dse_abandon_armed`](Self::dse_abandon_armed) they are **algorithm-essential state** and are
    /// maintained in a default release build. With the arm down and `stats` off they are never
    /// written, and the maintenance sites cost one predictable, never-taken branch — the
    /// `chuzr_set_enabled` runtime-flag pattern, not an always-on counter.
    pub(super) dse_cost_tau_density: f64,
    /// The pivotal-row BTRAN's result density (the same density HiGHS tracks for its own row) — one of the
    /// denominator terms: work the iteration performs *anyway*. Same EWMA rule as
    /// [`dse_cost_tau_density`](Self::dse_cost_tau_density).
    pub(super) dse_cost_ep_density: f64,
    /// The entering-column FTRAN's result density (the same density HiGHS tracks for its own column) — the other
    /// denominator term, also work the iteration performs anyway.
    pub(super) dse_cost_aq_density: f64,
    /// The PRICE row's result density — `α = ρᵀ[A | −I]` over `ntot` — the third
    /// denominator term of HiGHS's affordability measure (its pivot-row density), and work the
    /// iteration performs anyway. Read off the projection's touched set where it is tracked, and
    /// as the whole row where the projection ran untracked (ρ at or above 12.5% dense — where
    /// the ratio term could not fire regardless). Same EWMA rule as
    /// [`dse_cost_tau_density`](Self::dse_cost_tau_density).
    pub(super) dse_cost_ap_density: f64,
    /// Iterations whose costly-DSE measure cleared **HiGHS's** bar — the numerator of the
    /// "would HiGHS's own switch to Devex pricing have fired?" test. Deliberately kept to HiGHS's ratio-only criterion so
    /// it stays comparable with the 2026-08-11 sensor readings; our own criterion, which carries an
    /// absolute term besides, counts on
    /// [`dse_abandon_costly_iters`](Self::dse_abandon_costly_iters).
    pub(super) dse_cost_costly_iters: u64,
    /// Iterations on which the measure was evaluated at all (all three densities seeded),
    /// i.e. the denominator of both costly counts.
    pub(super) dse_cost_eval_iters: u64,
    /// The largest DSE-affordability measure seen, so a solve that never clears the bar still
    /// reports *how far* it was from clearing it — a bare zero count cannot distinguish "nowhere
    /// near" from "just under".
    // The largest DSE-affordability measure seen, so a cell that never clears the bar still
    // reports *how far* it was from clearing it — a bare zero count cannot distinguish "nowhere
    // near" from "just under".
    pub(super) dse_cost_measure_max: f64,
    /// **DSE abandonment — the arm.** `true` when `lp.simplex.method.dual.pricing.steepest.fallback = "devex"` is set *and* the running
    /// pricer is steepest-edge under the dual driver. It is the runtime flag that turns the per-role
    /// density sensor above from instrumentation into load-bearing input, and the only thing that
    /// lets [`dse_abandoned`](Self::dse_abandoned) ever become `true`. Never mutated after
    /// construction.
    pub(super) dse_abandon_armed: bool,
    /// **DSE abandonment — the one-way latch.** Once the cost criterion has been satisfied for
    /// long enough, steepest-edge is abandoned for the rest of the solve: no `τ = B⁻¹ρ` FTRAN, no
    /// Forrest–Goldfarb sweep, no write-back-on-select, no `m`-BTRAN recompute — the Devex
    /// reference-framework recurrence prices every remaining pivot instead. **Never returns to
    /// `false`**: a policy that oscillates would pay both transition costs repeatedly, and a
    /// mid-solve policy switch was measured losing to both constant policies.
    pub(super) dse_abandoned: bool,
    /// The iteration at which [`dse_abandoned`](Self::dse_abandoned) latched, `0` if it
    /// never did. Surfaced on [`Solution::dse_abandon_iter`] — the observable that says *when* the
    /// configuration changed, so a wall difference can be attributed to the switch rather than
    /// assumed from it.
    pub(super) dse_abandon_iter: u64,
    /// Iterations whose **einheit** cost criterion fired — HiGHS's ratio term OR our
    /// absolute term (see the `dse` module's constants). The numerator of the sustained-fraction
    /// guard, against [`dse_cost_eval_iters`](Self::dse_cost_eval_iters).
    pub(super) dse_abandon_costly_iters: u64,
    /// **The warm child's τ-cost guard — the arm** (`Options::reopt_tau_guard`). `true` only on
    /// a child the persistent handle dispatched on its parent's inherited steepest-edge weights:
    /// the per-role density sensor above is then load-bearing input exactly as under
    /// [`dse_abandon_armed`](Self::dse_abandon_armed), and the guard may trip. Never `true` on a
    /// cold solve, a Devex child, or a child the handle has latched. Set once at warm entry.
    pub(super) reopt_tau_guard_armed: bool,
    /// **The warm child's τ-cost guard — the settle.** Evaluated pivots the guard waits for
    /// before it reads the costly fraction (`Options::reopt_tau_guard_min_pivots`): the sensor's
    /// EWMAs start from the parent's τ reading and zero for the two denominator terms, so a
    /// fraction taken off the first few samples describes the warm-up, not the child.
    pub(super) reopt_tau_guard_min_pivots: u64,
    /// **The warm child's τ-cost guard — the trip.** Set by
    /// [`reopt_tau_guard_check`](Solver::reopt_tau_guard_check) once the criterion has been
    /// sustained; the dual loop exits at its next top with [`Status::IterationLimit`] and the
    /// driver reports [`StopReason::TauCostAbort`], which the handle reads as its cue to
    /// re-enter the node on Devex. One-way, like the abandonment latch.
    pub(super) reopt_tau_guard_tripped: bool,
    /// **CHUZR scan-share probe** — how many times the O(m) leaving-row sweep
    /// ([`dual_choose_leaving`](Solver::dual_choose_leaving)) ran across the solve. Each call
    /// visits every `i in 0..m`, so total row-visits are `chuzr_sweep_calls · m`; the ratio
    /// `chuzr_sweep_calls / iters` is the re-choose storm amplification (≥ 1, since the validated
    /// wrapper re-runs the sweep on each DSE write-back re-choose). This sizes whether an
    /// incremental infeasibility list would cut a measurable scan. Observation only — never changes
    /// the solve; gated behind `#[cfg(feature = "stats")]` so the recording compiles out of a
    /// default release build (the sweep runs every CHUZR under dual steepest edge, so a counter on
    /// it must not be always-on).
    // **CHUZR scan-share probe** — how many times the O(m) leaving-row sweep
    // ([`dual_choose_leaving`](Solver::dual_choose_leaving)) ran across the solve. Each call visits every
    // `i in 0..m`, so total row-visits are `chuzr_sweep_calls · m`; the ratio `chuzr_sweep_calls / iters`
    // is the re-choose storm amplification (≥ 1, since the validated wrapper re-runs the sweep on each
    // DSE write-back re-choose). This sizes whether an incremental infeasibility list (HiGHS
    // its maintained candidate set) would cut a measurable hard-tier scan — the prerequisite the maps set before
    // building that lever. Observation only — never changes the solve; gated behind
    // `#[cfg(feature = "stats")]` so the recording compiles out of a default release build (the sweep
    // runs every CHUZR under the dual+DSE carry, so a counter on it must not be always-on).
    #[cfg(feature = "stats")]
    pub(super) chuzr_sweep_calls: u64,
    /// **CHUZR scan-share probe — time attribution.** Total nanoseconds spent inside the
    /// `dual_choose_leaving` O(m) sweep loop across the solve (one `Instant` pair per call).
    /// Divided by the solve time it is the *fraction of the solve* the leaving-row scan consumes.
    /// The two clock reads per sweep are themselves measurement overhead, so this is gated with the
    /// counter and never ships.
    // **CHUZR scan-share probe — wall attribution.** Total nanoseconds spent inside the
    // `dual_choose_leaving` O(m) sweep loop across the solve (one `Instant` pair per call). Divided by
    // the solve wall it is the *fraction of wall* the leaving-row scan consumes — the decisive number
    // the maps ask for (is the scan a **material** hard-tier share now?). The two clock reads
    // per sweep are themselves measurement overhead, so this is gated with the counter and never ships.
    #[cfg(feature = "stats")]
    pub(super) chuzr_sweep_nanos: u64,
    /// **τ-solve time attribution (feature `ftran-profile`).** Total nanoseconds spent in
    /// [`dse_form_tau`](Solver::dse_form_tau) (the DSE `τ = B⁻¹ρ` FTRAN) across the solve. Divided
    /// by the solve time it is the τ-FTRAN's *share of the solve* — what the routing density
    /// profile can't give: a dense τ that is a small share of the solve is not worth a reroute even
    /// where recoverable. Printed to stderr at solve end alongside the `ftran-profile` histogram.
    // **τ-tax wall attribution (feature `ftran-profile`).** Total nanoseconds spent in
    // [`dse_form_tau`](Solver::dse_form_tau) (the DSE `τ = B⁻¹ρ` FTRAN) across the solve. Divided by the
    // solve wall it is the τ-FTRAN's *fraction of wall* — the prize-size the routing density profile
    // can't give: a dense τ that is a small wall slice is not worth a reroute even where
    // recoverable. Printed to stderr at solve end alongside the `ftran-profile` histogram.
    #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
    pub(super) tau_ftran_nanos: u64,
    /// **τ-solve time attribution — the second DSE leg (feature `ftran-profile`).** Total
    /// nanoseconds spent in the **per-pivot CHUZR-validation BTRAN** (`btran_leaving_row` inside
    /// [`dual_choose_leaving_validated`](Solver::dual_choose_leaving_validated)) — `ρ = B⁻ᵀe_p` +
    /// the exact `ρᵀρ`, the other half of the DSE per-pivot cost alongside
    /// [`tau_ftran_nanos`](Self::tau_ftran_nanos). Splitting the DSE per-pivot cost into its two
    /// legs shows which leg owns it (and whether either is a hyper-sparse-routable vs
    /// genuinely-dense cost). Printed at solve end.
    // **τ-tax wall attribution — the second DSE leg (feature `ftran-profile`).** Total nanoseconds
    // spent in the **per-pivot CHUZR-validation BTRAN** (`btran_leaving_row` inside
    // [`dual_choose_leaving_validated`](Solver::dual_choose_leaving_validated)) — `ρ = B⁻ᵀe_p` + the exact
    // `ρᵀρ`, the other half of the DSE per-pivot τ-tax alongside [`tau_ftran_nanos`](Self::tau_ftran_nanos).
    // Breaking the ~2.96× per-pivot factor into its two DSE legs tells us which leg owns the tax (and
    // whether either is a hyper-sparse-routable vs genuinely-dense cost). Printed at solve end.
    #[cfg(feature = "ftran-profile")]
    pub(super) validation_btran_nanos: u64,
    /// **DSE m-BTRAN recompute wall attribution (feature `ftran-profile`).** Total nanoseconds spent in
    /// the exact whole-vector [`recompute_dse_weights`](Solver::recompute_dse_weights) pass across the
    /// solve — summed over BOTH trigger sites (the smart/interval trigger in `dual_phase2` and the
    /// refactorize-tied recompute in `refactorize_basis`). This is the count-storm's DIRECT wall
    /// size: samply self-time scatters the m near-empty BTRANs into `reach`/`sort`/scatter buckets and
    /// under-attributes them, so a per-call timer is the only honest sizing of "is the recompute the
    /// residual wall driver on this instance?". Printed to stderr at solve end.
    // also under `iter-profile` so the per-leg table CLOSES over the DSE lane —
    // the recompute was previously visible only in a different (slower) build, which made
    // its share incomparable with the other legs.
    #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
    pub(super) dse_recompute_nanos: u64,
    /// **Per-recompute nanos DISTRIBUTION (feature `ftran-profile`).** Each individual
    /// [`recompute_dse_weights`](Solver::recompute_dse_weights) pass's wall, in call order — so a
    /// per-call histogram (p50/p90/p99/max) can test whether the recompute cost is a FAT TAIL (a
    /// few late recomputes, on rotted weights → denser ρ → costly `eᵢ` BTRANs, dominate) vs.
    /// uniform. The sustain schedule removes the periodic/refactorize recomputes but keeps the
    /// divergence net, so which recomputes it removes — the cheap ones or the tail — decides what
    /// it saves. Printed to stderr at solve end alongside the sum.
    // **Per-recompute nanos DISTRIBUTION (feature `ftran-profile`).** Each individual
    // [`recompute_dse_weights`](Solver::recompute_dse_weights) pass's wall, in call order — so a
    // per-call histogram (p50/p90/p99/max) can test whether the recompute cost is a FAT TAIL (a few
    // late recomputes, on rotted weights → denser ρ → costly `eᵢ` BTRANs, dominate) vs. uniform. The
    // sustain lever removes the periodic/refactorize recomputes but keeps the divergence net, so
    // "which recomputes does it remove — the cheap ones or the tail?" decides the realized greenbea
    // prize. Printed to stderr at solve end alongside the sum.
    #[cfg(feature = "ftran-profile")]
    pub(super) dse_recompute_samples: Vec<u64>,
    /// **per-pivot decomposition (feature `iter-profile`).** Total nanoseconds per dual phase-2
    /// component, accumulated across the solve and printed at solve end — the direct
    /// µs-by-component split for a model whose cost is per iteration. `Cell` because the BFRT sites
    /// record from `&self` (the [`bfrt_frac_ewma`](Self::bfrt_frac_ewma) pattern). Components:
    /// CHUZR (the validated leaving choice incl. its BTRAN), the pivot-row projection, the BFRT
    /// breakpoint collect, the BFRT walk (heap/sort + group logic), the empty-flip fallback re-test
    /// (+ its call count), the flip fold (`apply_bound_flips`: one FTRAN + O(m) fold), the pivot
    /// commit (`apply_step`: FT update + basis swap), the reduced-cost update, and the DSE rank-1
    /// sweep. τ-FTRAN and entering-FTRAN ride the existing `ftran-profile`/`lane2-profile` timers.
    // **per-pivot decomposition (feature `iter-profile`).** Total nanoseconds per dual phase-2
    // component, accumulated across the solve and printed at solve end — the direct µs-by-component
    // split for a per-iteration-cost cell (csched007). `Cell` because the BFRT sites record from
    // `&self` (the [`bfrt_frac_ewma`](Self::bfrt_frac_ewma) pattern). Components: CHUZR (the
    // validated leaving choice incl. its BTRAN), the pivot-row projection, the BFRT breakpoint
    // collect, the BFRT walk (heap/sort + group logic), the empty-flip fallback re-test (+ its call
    // count), the flip fold (`apply_bound_flips`: one FTRAN + O(m) fold), the pivot commit
    // (`apply_step`: FT update + basis swap), the reduced-cost update, and the DSE rank-1 sweep.
    // τ-FTRAN and entering-FTRAN ride the existing `ftran-profile`/`lane2-profile` timers.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_project_nanos: std::cell::Cell<u64>,
    /// The leaving-row choice's legs (`iter-profile`): the choice itself, the list rebuilds,
    /// the dirty-queue drain, the list scan, the maintained-sweep fallback and the validation
    /// BTRAN, plus the rechoices, the dirty entries drained and the list entries scanned.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_choose_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_rebuild_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_dirty_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_scan_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_maint_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_vbtran_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_rechoices: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_dirty_drained: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_list_scanned: std::cell::Cell<u64>,
    /// At each cutoff rebuild: the rows strictly above the cutoff, the rows tied at it, and
    /// the compatible rows admitted by the positive-edge band below it.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_rb_above: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_rb_tied: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_chuzr_rb_band: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_collect_nanos: std::cell::Cell<u64>,
    /// **decomposition probe (measurement-only).** Which arm the BFRT's breakpoint collect
    /// took, and how many candidate slots it VISITED — `alpha_touched.len()` on the support walk,
    /// `ntot` on the dense sweep. `bfrt_scanned_total` cannot serve as this denominator: it counts
    /// only candidates surviving the `Nonbasic` and `|α| > feas` guards, i.e. the usable support,
    /// so "usable ÷ visited" needs the trip count measured here.
    #[cfg(feature = "iter-profile")]
    pub(super) collect_sparse_arm: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) collect_dense_arm: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) collect_visited: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_walk_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_rtfb_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_rtfb_calls: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_flip_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_pivot_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_upd_duals_nanos: std::cell::Cell<u64>,
    /// absorption passes that walked the whole support (no candidates collected), the entries
    /// they visited, and what they absorbed — sizes the zero-step skip.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_absorb_full_walks: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_absorb_full_walk_entries: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_absorb_full_walk_absorbed: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_dse_nanos: std::cell::Cell<u64>,
    /// The [`ip_pivot_nanos`](Self::ip_pivot_nanos) sub-split: the dense O(m) `x_B`
    /// fold, the FT update proper, and the post-update tail (eta-budget rebuild / long-chain +
    /// periodic `recompute_basic_values` resyncs). `pivot − (xfold + ftupd + ptail)` is swap
    /// bookkeeping.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_xfold_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_ftupd_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_ptail_nanos: std::cell::Cell<u64>,
    /// **`pivot_tail` split.** The tail wraps a three-way mutually exclusive branch and grows
    /// superlinearly with `m`. Cadence and per-event cost call for opposite remedies, so they must
    /// be separated: these three time the branches while `eta_budget_refactorizes` / `xb_resyncs` /
    /// `xb_periodic_resyncs` already count their events. Time ÷ count is the per-event cost.
    // **`pivot_tail` split.** The tail wraps a three-way mutually exclusive branch, and the
    // ladder showed it is the **superlinear** sub-leg (9.9× against m's 8.3×, 54% of `pivot` at
    // m=7000). Cadence and per-event cost imply *opposite* levers, so they must be separated: these
    // three time the branches while `eta_budget_refactorizes` / `xb_resyncs` /
    // `xb_periodic_resyncs` already count their events. Time ÷ count is the per-event cost.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_ptail_rebuild_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_ptail_longchain_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_ptail_periodic_nanos: std::cell::Cell<u64>,
    /// **BFRT flip-step policy probe (feature `iter-profile`, measurement only).** Sizes why
    /// `bound_flip_steps` can run several times more BFRT solves than a group-0 band would. The
    /// counterfactual replays a **group-0 band** on our own breakpoint list: it sets `work_theta =
    /// minⱼ (|d̄ⱼ| + Td)/|αⱼ|` — a Harris relaxation whose slack is the tolerance divided by *each
    /// candidate's own pivot* — and forms group 0 as `{j : rⱼ ≤ work_theta}`. Forming only one
    /// group leaves the flip range **empty** — no BFRT solve. Our band is in *ratio* space (`rⱼ ≤
    /// t_min + feas·(1+t_min)`), i.e. `|αⱼ|` times narrower. `hb_g0_stop` counts the calls that
    /// band alone would have ended; `flip_hb_stop` is the overlap with our own non-empty flip sets
    /// — the removable flip-step excess. Every field is a pure counter behind the feature gate, and
    /// the scans that feed them compile out with it.
    // **BFRT flip-step policy probe (feature `iter-profile`, measurement only).** Sizes *why* our
    // `bound_flip_steps` runs 2–8× HiGHS's own BFRT-solve count on the Cruise heavies. The
    // counterfactual replays HiGHS's **group-0 band** on our own breakpoint list: its candidate-admission step
    // sets `work_theta = minⱼ (|d̄ⱼ| + Td)/|αⱼ|` — a Harris relaxation
    // whose slack is the tolerance divided by *each candidate's own pivot* — and
    // forms group 0 as `{j : rⱼ ≤ work_theta}`. HiGHS's own long-step selection
    // forming only one group leaves the flip range **empty** — no BFRT solve. Our band is in *ratio* space (`rⱼ ≤ t_min +
    // feas·(1+t_min)`), i.e. `|αⱼ|` times narrower. `hb_g0_stop` counts the calls HiGHS's band
    // alone would have ended; `flip_hb_stop` is the overlap with our own non-empty flip sets — the
    // removable flip-step excess. Every field is a pure counter behind the feature gate, and the
    // scans that feed them compile out with it.
    #[cfg(feature = "iter-profile")]
    pub(super) ip_hb_calls: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_hb_g0_stop: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_hb_g0_nonboxed: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_ours_flipped: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_flip_hb_stop: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_g0_ours_sum: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_g0_hb_sum: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_groups_flipped: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_degen_flips: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_flip_rows: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) ip_flip_ftrans: std::cell::Cell<u64>,
    /// **BFRT** — total **bound flips** taken across the solve (boxed nonbasics moved to their
    /// opposite bound during the long-step ratio test). Surfaced on [`Solution::bound_flips`]; `0` when
    /// [`DualRatioConfig::bound_flip`] is off or on a 0 %-boxed instance (`degen3`/`25fv47`). With
    /// [`bound_flip_steps`](Self::bound_flip_steps) it gives the average flips-per-long-step, the
    /// mechanism signal for the iteration win on boxed LPs. Diagnostics only.
    pub(super) bound_flips: u64,
    /// **BFRT** — how many dual pivots took at least one bound flip (a genuine *long* step). The
    /// fraction `bound_flip_steps / iters` is the share of pivots BFRT lengthened; `bound_flips /
    /// bound_flip_steps` is the average flips folded into one CHUZR+pivot. Diagnostics only.
    pub(super) bound_flip_steps: u64,
    /// Farkas-ray **seed**: set to `Some((row, sign))` when the dual loop concludes the primal
    /// is infeasible — the leaving row with no eligible entering variable, and the sign of the
    /// unbounded dual direction. The full ray `y = sign·B⁻ᵀ e_row` is reconstructed from this seed by
    /// one BTRAN in [`finish`](Solver::finish), so the optimal path pays nothing.
    pub(super) farkas_seed: Option<(usize, f64)>,

    /// **anti-degeneracy cost perturbation**, length `ntot`, applied to `self.core.cost` before the
    /// dual phase-2 spine and stripped (`cost −= perturb`) at the cleanup boundary so the optimum is at
    /// the **true** costs. Empty (never allocated) unless [`DualConfig::perturb`] is on and the basis
    /// was not near-optimal at phase-2 entry. The directed sign (toward each variable's dual-feasible
    /// bound) keeps the perturbed problem dual-feasible while breaking degenerate ties (HiGHS
    /// its cost-perturbation step); the strip-before-declare is mandatory (declaring on a perturbed basis is a
    /// false status — ``/`` cleanup family).
    ///
    /// **The phase-2 cost shifts live here too.** When the entering variable's reduced cost is
    /// wrong-signed the dual step is zero and its cost is shifted so `d̄_q = 0` exactly, the same
    /// zero-step-plus-shift handling HiGHS applies to its own dual update; when a from-scratch recompute finds a one-sided or free nonbasic
    /// wrong-signed it is shifted to zero the same way, mirroring HiGHS's own recompute-time correction. Both
    /// are recorded here (allocated on demand), so the one strip removes perturbation and shifts
    /// alike and the primal cleanup that follows a non-empty strip re-optimizes at the true costs.
    pub(super) perturb: Vec<f64>,
    /// observables — how often the phase-2 loop had to repair a dual infeasibility: cost
    /// shifts on a wrong-signed entering variable, and the flips / shifts a from-scratch recompute
    /// applied. Non-zero means the maintained duals had drifted wrong-signed since the last recompute.
    pub(super) entering_cost_shifts: u64,
    pub(super) recompute_dual_flips: u64,
    pub(super) recompute_dual_shifts: u64,
    /// The near-optimal gate declined the cost perturbation at phase-2 entry and no perturbation
    /// has been applied since. While set, the first from-scratch recompute that exposes a
    /// wrong-signed nonbasic applies the perturbation instead of flipping — the entry census
    /// (few, small primal infeasibilities) predicted a short re-solve, and a recompute that finds
    /// dual infeasibilities is the evidence it was wrong: the solve is a degenerate grind whose
    /// tie-group overshoots are accumulating on every dual-degenerate column, and flipping them
    /// all at once destroys the primal point. Cleared by every applied perturbation.
    pub(super) perturb_declined: bool,
    /// How many times the recompute-time correction applied the declined perturbation (above).
    pub(super) recompute_perturbations: u64,
    /// dual-side strip observables — strip → repair → re-solve rounds taken after the
    /// cost-shift phase 1's shifted optimum, and the boxed flips / one-sided re-shifts the rounds
    /// applied. All zero on the bound-flip carry (which never shifts costs in phase 1) and on a
    /// cost-shift solve whose strip exposed nothing.
    pub(super) strip_rounds: u64,
    pub(super) strip_flips: u64,
    pub(super) strip_reshifts: u64,
    /// Pivots the exact final cleanup of the cost-shift path took
    /// (`Solution::exact_cleanup_pivots`).
    pub(super) exact_cleanup_pivots: u64,
    /// Pivot choices the loop dropped because the cross-check's rebuild repaired the basis under
    /// them (`Solution::dual_choices_dropped_after_repair`).
    pub(super) stale_after_repair: u64,
    /// Set when a phase-1 strip changes a cost and the maintained reduced costs stay marked valid
    /// (the default); cleared by the next from-scratch recompute. A loop that starts while it is
    /// set prices on reduced costs of the costs before the strip.
    // Set when a phase-1 strip changes a cost and the maintained reduced costs stay marked valid
    // (the carry); cleared by the next from-scratch recompute. A loop that starts while it is set
    // prices on reduced costs of the costs before the strip.
    pub(super) d_predates_strip: bool,
    /// Phase-1 rounds and handoff phase 2s that started while `d_predates_strip` was set (`0` with
    /// `Options::costshift_strip_recompute` on), and the strips the option answered by marking the
    /// reduced costs stale.
    // Phase-1 rounds and handoff phase 2s that started while `d_predates_strip` was set (the
    // carry's stale entries; `0` with `Options::costshift_strip_recompute` on), and the strips the
    // lever answered by marking the reduced costs stale. The lever's observables.
    pub(super) phase1_stale_entries: u64,
    pub(super) phase1_strip_recomputes: u64,

    /// **Per-row edge weights**, one per basis **row** `i` (length `m`) — what the weighted leaving
    /// rules divide `Δᵢ²` by. Empty (never allocated) under [`EdgeWeightMode::DualDantzig`], so Dantzig
    /// pays nothing.
    ///
    /// What the numbers *mean* is the pricer's business, and the two weighted rules disagree:
    /// - [`EdgeWeightMode::DualSteepestEdge`] — the exact edge norms `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, maintained by
    ///   the Forrest–Goldfarb recurrence and validated against `ρᵀρ` at selection. Reset to unit at every
    ///   from-scratch refactorize (the logical basis `B=I` has exact unit norms, and a fresh factor has
    ///   no eta chain for the cheap update to ride).
    /// - [`EdgeWeightMode::DualDevex`] — the reference-framework weights, a lower bound on the edge
    ///   norm restricted to [`devex_reference`](Self::devex_reference), maintained by a `max` recurrence
    ///   and re-anchored by restarting the framework (the `devex` module).
    ///
    /// CHUZR reads them identically either way, which is why they share one vector and one scoring path.
    pub(super) dse_weight: Vec<f64>,
    /// **Devex reference set**, length `ntot`: `true` for a variable that was **basic** when the
    /// current framework was set up. Frozen for the framework's lifetime — the exact pivotal weight is
    /// the pivotal row's squared norm restricted to these variables.
    ///
    /// **Empty means "no framework yet"**, which is also how a caller asks for one: clearing it (the
    /// rank-repair path does) makes the next pivot rebuild against the basis it left behind. Never
    /// allocated unless [`EdgeWeightMode::DualDevex`] is selected.
    pub(super) devex_reference: Vec<bool>,
    /// **Devex — the exact reference-framework weight of the pivotal row**, captured from the pivotal row
    /// *before* the basis swap and consumed by the weight update after it. Meaningless outside that
    /// window; stale between pivots by design.
    pub(super) devex_pivotal_exact: f64,
    /// **Devex — pivots taken under the current framework.** Algorithm-essential: the age half of the
    /// framework-restart test. Reset to `0` by every framework setup.
    pub(super) devex_framework_iters: u64,
    /// **Devex — total weight updates across the solve** (surfaced on [`Solution::devex_iters`]). The
    /// non-vacuity observable: `> 0` exactly when the Devex recurrence actually ran, so a same-optimum
    /// gate cannot pass by the pricer being a silent no-op. Maintained **unconditionally** (not behind a
    /// profiling feature) so the oracle test reads it in a plain `--release` build; `0` under every other
    /// pricer, which is what makes it discriminating.
    pub(super) devex_iters: u64,
    /// **Devex — framework restarts after the initial setup** (surfaced on [`Solution::devex_resets`]).
    /// The accuracy story in one number: how often the maintained weights drifted far enough from their
    /// exact reference-framework value to be thrown away. Read against
    /// [`devex_iters`](Self::devex_iters) for the churn rate.
    pub(super) devex_resets: u64,
    /// **positive-edge — per-row compatibility partition** (length `m`): `compatible[i] = true`
    /// when basic row `i`'s pivot is non-degenerate (`|wDual[i]| < `[`POSITIVE_EDGE_EPS_COMPAT`]) at the
    /// last refresh. Read O(1) per candidate by [`dual_choose_leaving`](Solver::dual_choose_leaving).
    /// Rebuilt on the [`POSITIVE_EDGE_CADENCE`] cadence (and on refactorize) by
    /// [`positive_edge_refresh`](Solver::positive_edge_refresh) from the aggregate FTRAN. **Empty unless
    /// [`PositiveEdgeConfig::enabled`] is armed**, so the base solve pays nothing. A stale partition
    /// between refreshes only ever picks a *different equally-valid* leaving row among DSE near-ties —
    /// never a wrong optimum (oracle-gated regardless).
    pub(super) positive_edge_compatible: Vec<bool>,
    /// **positive-edge — FTRAN result buffer** for the aggregate `wDual = B⁻¹(A_D·ρ)` (length `m`),
    /// reused across refreshes so the cadence rebuild never reallocates. Empty unless armed.
    pub(super) positive_edge_w: Vec<f64>,
    /// **positive-edge — FTRAN input scratch** for the row-space aggregate `A_D·ρ` (length `m`),
    /// cleared and refilled each refresh (hoisted out of the per-refresh `vec![0.0; m]`), reused
    /// across the [`POSITIVE_EDGE_CADENCE`] rebuilds so the aggregation never reallocates. Empty unless armed.
    pub(super) positive_edge_agg: Vec<f64>,
    /// **positive-edge — next pivot index at which to rebuild the partition** (the
    /// [`POSITIVE_EDGE_CADENCE`] cadence). A from-scratch refactorize sets this to `iters` so the next
    /// loop iteration rebuilds (jump-detection — `B⁻¹` changed wholesale). `0` (rebuild immediately) at
    /// startup. Only consulted when armed.
    pub(super) positive_edge_next_refresh: u64,
    /// **positive-edge — non-vacuity counter (surfaced on [`Solution::positive_edge_overrides`]).**
    /// How many CHUZR iterations the compatibility filter actually **overrode** the base pricer's leaving
    /// choice — preferred a compatible row over the plain DSE max. The same-optimum gate's non-vacuity
    /// arm asserts this is `> 0` on a degenerate instance so the gate cannot pass by the filter being a
    /// silent no-op. `0` unless armed (and `0` when the effective `psi ≥ 1`, the off-as-tie-break
    /// config). Maintained **unconditionally** (not behind a profiling feature) so the oracle test reads
    /// it in a plain `--release` build.
    pub(super) positive_edge_overrides: u64,
    /// **Bland arming — firing counter (surfaced on [`Solution::dual_bland_picks`]).** How many
    /// **accepted** dual CHUZR leaving-row picks were made by the Bland anti-cycling rule
    /// (lowest-index; [`Solver::dual_bland_active`] true at the pick). `> 0` proves the Bland
    /// regime actually chose pivots — a test of pure Bland reads it, because a forced `Optimal`
    /// with this at `0` would be the default answer wearing Bland's label. Maintained
    /// **unconditionally** (not behind a profiling feature) so the test reads it in a plain
    /// `--release` build; one branch + increment per CHUZR accept, off the per-candidate loop.
    // **Bland arming — non-vacuity counter (surfaced on [`Solution::dual_bland_picks`]).**
    // How many **accepted** dual CHUZR leaving-row picks were made by the Bland anti-cycling rule
    // (lowest-index; [`Solver::dual_bland_active`] true at the pick). `> 0` proves the Bland regime
    // actually chose pivots — the pure-Bland pin's non-vacuity arm reads it, because a forced
    // `Optimal` with this at `0` would be the carry's answer wearing Bland's label. Maintained
    // **unconditionally** (not behind a profiling feature) so the gate reads it in a plain
    // `--release` build; one branch + increment per CHUZR accept, off the per-candidate loop.
    pub(super) bland_picks: u64,
    /// **The [`bland_picks`](Self::bland_picks) complement (surfaced on
    /// [`Solution::dual_ordinary_picks`]).** Accepted dual CHUZR picks made by the ordinary rule
    /// (Dantzig/DSE/Devex, [`Solver::dual_bland_active`] false). Under a forced trigger of `T` the
    /// ordinary rule can only fire in the pre-arm window, so the pin's arming assertion is
    /// `ordinary ≤ T` per arming epoch — a fallback's `core.iters = 0` reset opens a fresh
    /// window, and this counter is what makes that disarm visible instead of silent.
    pub(super) ordinary_picks: u64,
    /// Scratch for the DSE column `τ = B⁻¹ρ` (one extra FTRAN per dual pivot), in dual form so the
    /// FTRAN can take the hyper-sparse path (its `.values` are dense-readable — `0` off the support —
    /// so the rank-1 sweep reads `τ[i]` directly). Reused so the weight update never allocates.
    pub(super) dse_tau: SparseVec,
    /// **sustain** — did the *most recent* basis-changing pivot's Forrest–Tomlin eta update get
    /// **rejected** (`SparseLu::update` returned `false` — a numerically unstable spike/pivot),
    /// forcing the from-scratch rebuild? Written unconditionally at the `apply_step` update site;
    /// read by the sustain sweep decision: a rejected update is a numerical red flag on exactly the
    /// quantities the rank-1 sweep would consume (`γ_new = w_p/α_p²` with an ugly pivot injects
    /// garbage weights), so sustain keeps the default sweep-skip for those pivots and sweeps only
    /// across *representational* (eta-budget) rebuilds. Untouched (stale) on bound-flip pivots,
    /// which never reach the sweep.
    // **sustain** — did the *most recent* basis-changing pivot's Forrest–Tomlin eta update get
    // **rejected** (`SparseLu::update` returned `false` — a numerically unstable spike/pivot), forcing
    // the from-scratch rebuild? Written unconditionally at the `apply_step` update site; read by the
    // sustain sweep decision: a rejected update is a numerical red flag on exactly the quantities the
    // rank-1 sweep would consume (`γ_new = w_p/α_p²` with an ugly pivot injects garbage weights), so
    // sustain keeps the carry's sweep-skip for those pivots and sweeps only across *representational*
    // (eta-budget) rebuilds. Untouched (stale) on bound-flip pivots, which never reach the sweep.
    pub(super) ft_update_rejected: bool,
    /// **sustain — the armed decision:** [`DseConfig::sustain`] AND `m ≥` [`DSE_SUSTAIN_MIN_ROWS`]
    /// (the size-scaled economics gate — see the constant). Resolved once at construction; every
    /// sustain read (layer-3 gate, τ re-form, sweep-skip, periodic floor) uses this, so a below-bar
    /// solve is byte-identical to the default with the flag on.
    // **sustain — the armed decision:** [`DseConfig::sustain`] AND `m ≥`
    // [`DSE_SUSTAIN_MIN_ROWS`] (the size-scaled economics gate — see the constant). Resolved once at
    // construction; every sustain read (layer-3 gate, τ re-form, sweep-skip, periodic floor) uses
    // this, so a below-bar solve is byte-identical to the carry with the flag on.
    pub(super) dse_sustain_active: bool,
    /// **sustain — sweeps across rebuilds.** How many refactorized pivots ran the full rank-1 sweep
    /// where the default would have skipped it (sustain change *a*; change *b* is the recompute
    /// drop, observable on [`Solution::dse_recomputes`]). The firing counter for the sweep half of
    /// sustain: `0` with it off and below the m-bar, ≈ the DSE-phase rebuild count when sustain is
    /// armed. Surfaced on [`Solution::dse_refactor_sweeps`].
    // **sustain — sweeps across rebuilds.** How many refactorized pivots ran the full rank-1
    // sweep where the carry would have skipped it (sustain change *a*; change *b* is the recompute
    // drop, observable on [`Solution::dse_recomputes`]). The cert's non-vacuity observable for the
    // sweep half of the lever: `0` under the carry and below the m-bar, ≈ the DSE-phase rebuild
    // count when sustain is armed. Surfaced on [`Solution::dse_refactor_sweeps`].
    pub(super) dse_refactor_sweeps: u64,
    /// **Exact-on-accept writes** — accepted DSE CHUZR rows whose stored weight was replaced by the
    /// exact norm before the recurrence consumed it (`DseConfig::exact_on_accept`). `0` with the
    /// option off; its guard-only firing counter. Surfaced on [`Solution::dse_exact_writes`].
    // **Exact-on-accept writes** — accepted DSE CHUZR rows whose stored weight was replaced by the
    // exact norm before the recurrence consumed it (`DseConfig::exact_on_accept`). `0` under the
    // carry; the lever's guard-only firing observable. Surfaced on [`Solution::dse_exact_writes`].
    pub(super) dse_exact_writes: u64,
    /// **Bound-flip perturbation — costs perturbed at the phase-1→2 handoff**
    /// (`DualConfig::perturb_on_boundflip_phase1`,
    /// ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)). `0` when the
    /// option is off or the near-optimal gate skipped it; the count of nonbasic costs the
    /// perturbation touched otherwise. Surfaced on [`Solution::perturb_bound_flip_applied`].
    // **Bound-flip perturbation — costs perturbed at the phase-1→2 handoff**
    // (`DualConfig::perturb_on_boundflip_phase1`, ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)). `0` when the lever is off or the near-optimal
    // gate skipped it; the count of nonbasic costs the perturbation touched otherwise. The
    // lever's firing observable. Surfaced on [`Solution::perturb_bound_flip_applied`].
    pub(super) perturb_bound_flip_applied: u64,
    /// **Perturb-before-phase-1 — costs perturbed at the bound-flip phase-1 entry**
    /// (`DualConfig::perturb_before_phase1`). `0` when the option is off or the near-optimal gate
    /// skipped it; the count of costs the entry perturbation touched otherwise. Surfaced on
    /// [`Solution::perturb_before_phase1_applied`].
    // **Perturb-before-phase-1 — costs perturbed at the bound-flip phase-1 entry**
    // (`DualConfig::perturb_before_phase1`). `0` when the lever is off or the near-optimal gate
    // skipped it; the count of costs the entry perturbation touched otherwise. The lever's
    // guard-only firing observable. Surfaced on [`Solution::perturb_before_phase1_applied`].
    pub(super) perturb_before_phase1_applied: u64,
    /// **Warm re-solve entries whose cost perturbation was APPLIED** — one per `reoptimize`
    /// entry that perturbed, on either arm. Paired with
    /// [`perturb_warm_entry_declined`](Self::perturb_warm_entry_declined); a cold solve never
    /// reaches this entry point, so both stay `0`. Surfaced on
    /// [`Solution::perturb_warm_entry_applied`].
    pub(super) perturb_warm_entry_applied: u64,
    /// **Warm re-solve entries whose cost perturbation was DECLINED by the near-optimal gate**
    /// (`DualConfig::perturb_warm_at_entry` off — the default). This is exactly the set of entries
    /// the ungated setting would perturb and the default does not, so it says whether the two
    /// settings can differ at all on a workload. `0` under the ungated setting by construction.
    /// Surfaced on [`Solution::perturb_warm_entry_declined`].
    // **Warm re-solve entries whose cost perturbation was DECLINED by the near-optimal gate**
    // (`DualConfig::perturb_warm_at_entry` off — the carry). This is exactly the set of entries
    // the ungated arm would perturb and the carry does not, so the pair says whether the two arms
    // can differ at all on a workload. `0` under the ungated arm by construction. Surfaced on
    // [`Solution::perturb_warm_entry_declined`].
    pub(super) perturb_warm_entry_declined: u64,
    /// **Published perturbation scope — basic variables whose cost the perturbation touched**
    /// (`DualConfig::perturb_scope == All`). `0` under the default scope by construction (it skips
    /// every basic variable); the scope's guard-only firing counter. Surfaced on
    /// [`Solution::perturb_basic_applied`].
    // **Published perturbation scope — basic variables whose cost the perturbation touched**
    // (`DualConfig::perturb_scope == All`). `0` under the carry scope by construction (it skips
    // every basic variable); the scope's guard-only firing observable. Surfaced on
    // [`Solution::perturb_basic_applied`].
    pub(super) perturb_basic_applied: u64,
    /// **Nonbasic costs the default-scope perturbation moved**, summed over every application in
    /// this solve — `0` when the near-optimal gate declined every time. Measurement only; see
    /// [`Solution::perturb_nonbasic_applied`].
    // **Nonbasic costs the carry-scope perturbation moved**, summed over every application in
    // this solve — `0` when the near-optimal gate declined every time. Measurement only; see
    // [`Solution::perturb_nonbasic_applied`].
    pub(super) perturb_nonbasic_applied: u64,
    /// **firing and sizing counters.** `hits` counts sweeps that took the support path; `visited` /
    /// `scanned` are the rows actually touched vs the rows a `0..m` scan would have touched, so `1 - visited/scanned`
    /// is the measured dead fraction removed. Pure measurement — absent from a
    /// default release build.
    // **non-vacuity + prize instruments.** `hits` counts sweeps that took the support path;
    // `visited` / `scanned` are the rows actually touched vs the rows the carry's `0..m` scan
    // would have touched, so `1 - visited/scanned` is the measured dead fraction removed. Pure
    // measurement — absent from a default release build (`instrumentation-gating`).
    #[cfg(feature = "iter-profile")]
    pub(super) dse_sweep_sparse_hits: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) dse_sweep_visited: u64,
    #[cfg(feature = "iter-profile")]
    pub(super) dse_sweep_scanned: u64,
    /// **bound-flip→cost-shift fallback.** Set by [`dual_phase1_bound_flip`](Self::dual_phase1_bound_flip)
    /// when its synthetic-bound subproblem fails to establish a dual-feasible handoff (a degenerate
    /// small/boxed pathology, not an instance property — see that method). The dispatch in
    /// [`run`](Solver::run) checks this flag and, when set, re-runs the solve via the robust cost-shifting
    /// phase 1. `false` on any path that does not hit that pathology — so the bound-flip carry is
    /// unchanged wherever it works.
    pub(super) bound_flip_phase1_fell_back: bool,
    /// **handoff observable.** The bound-flip **post-handoff** dual-loop iteration count — how many
    /// true-bounds dual pivots the loop ran before it either converged or tripped the early-abandon
    /// window. Equal to the abandon window ([`Phase1Strategy::abandon_window`]) when the loop
    /// *abandoned* (`bound_flip_phase1_fell_back == true`), or to the convergence count when it
    /// converged. Recorded once, just after the post-handoff loop, **before** any cost-shift retry
    /// overwrites `phases.primal2`. On a degenerate root it reads the abandon window, so an
    /// `Adaptive` solve (5000 / `ntot`) reads strictly below a `Conservative` solve (20000). `0`
    /// when bound-flip never reached the post-handoff loop (synthetic-only conclusion, the primal
    /// driver, a warm dual root). Diagnostics only — it never changes the solve.
    // **handoff observable.** The bound-flip **post-handoff** dual-loop iteration count — how many
    // true-bounds dual pivots the loop ran before it either converged or tripped the early-abandon
    // window. Equal to the abandon window ([`Phase1Strategy::abandon_window`]) when the loop *abandoned*
    // (`bound_flip_phase1_fell_back == true`), or to the convergence count when it converged. Recorded
    // once, just after the post-handoff loop, **before** any cost-shift retry overwrites
    // `phases.primal2`. The [`Phase1Strategy`] non-vacuity observable: on a degenerate root it reads the
    // abandon window, so an `Adaptive` solve (5000 / `ntot`) reads strictly below a `Conservative` solve
    // (20000), proving the lever cut the wasted bound-flip pass. `0` when bound-flip never reached the
    // post-handoff loop (synthetic-only conclusion, the primal driver, a warm dual root). Diagnostics /
    // gate observable only — it never changes the solve.
    pub(super) bound_flip_handoff_iters: u64,
    /// Armed only while the SYNTHETIC phase-1 loop runs, so the budget cannot abandon a
    /// real phase-2 solve. `Some(cap)` inside `dual_phase1_bound_flip`'s round, `None` everywhere
    /// else — the same arm/disarm shape as `bound_flip_handoff_cap`.
    pub(super) phase1_stall_cap: Option<u64>,
    /// How many times the stall budget fired: `> 0` on a grinding model with the budget on, `== 0`
    /// on the same model with it off.
    // How many times the stall budget fired. The two-sided non-vacuity observable: `> 0` in the
    // lever arm on a grinding cell, `== 0` in the carry arm on the same cell.
    pub(super) phase1_stall_abandons: u64,
    /// **abandoned-attempt observables — the pair that survives the reset.** When the
    /// bound-flip phase 1 abandons, the retry sets `core.iters = 0` and re-takes every phase
    /// snapshot, so the discarded attempt's cost vanishes from every other observable: the census
    /// then books it as "setup" and names the wrong mechanism.
    /// These two are captured in [`run`](Solver::run) immediately *before* that reset.
    ///
    /// `_wall_secs` is the whole `dual_phase1_bound_flip` span (the `phases.phase1` delta the retry
    /// is about to overwrite); `_iters` is the attempt's own pivot count. Both `0` when phase 1 did
    /// not abandon, which is also the only reading a non-fell-back solve can have — pair them with
    /// [`bound_flip_phase1_fell_back`](Self::bound_flip_phase1_fell_back) to tell "did not abandon"
    /// from "abandoned instantly".
    ///
    /// **`_iters` can read `0` on a solve that abandons.** A probe can count thousands of extra
    /// *projections* while the *committed* count is zero, so those two observables can disagree by
    /// orders of magnitude. The zero is itself the diagnostic — the grind is not made of committed
    /// pivots — and it is why a work-priced abandon budget cannot be triggered by counting them.
    /// The count stays first-class because a budget must read the attempt's own count at run time
    /// rather than difference two other counters, and a pivot-driven abandon would show up here.
    ///
    /// Ungated, like the siblings above: both values are already computed by the solver for
    /// its own use, so recording them adds **no scan and no hot-path work** — two moves on a cold
    /// branch taken at most once per solve (`instrumentation-gating` §3). A gated version could not
    /// serve the purpose, since every future census would need a special build to see it.
    // **Measured: `_iters` reads `0` on both cells that abandon.**'s probe counted ~8576
    // extra *projections* on `mushroom-best`; the *committed* count is zero, so those two
    // observables disagree by three orders of magnitude and what consumes the 1.12 s is not
    // settled. The zero is itself the diagnostic — the grind is not made of committed pivots — and
    // it is why a work-priced abandon budget cannot be triggered by counting them. The count stays
    // first-class because a budget must read the attempt's own count at run time rather than
    // difference two other counters, and a pivot-driven abandon would show up here.
    pub(super) phase1_abandoned_wall_secs: f64,
    pub(super) phase1_abandoned_iters: u64,
    /// **grind attribution (measurement-only, `iter-profile`).** Where
    /// [`dual_phase1_bound_flip`](Self::dual_phase1_bound_flip) spends its wall — the question
    /// opened by measuring 1.12 s of abandoned attempt against **zero** committed
    /// iterations.
    ///
    /// One accumulator per term, and `_correct_nanos` / `_count_nanos` are deliberately **not**
    /// shared: the two passes are the same shape run at different points in each round, and
    /// merging them would hide whether the loop pays to *correct* the dual infeasibilities or to
    /// *verify* they are gone — which imply different fixes. Phase 1 runs once per solve and is
    /// off the pivot hot path, so these timers cannot distort what they measure.
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_setup_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_correct_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_recompute_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_phase2_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_count_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_restore_nanos: std::cell::Cell<u64>,
    /// Correct-and-resolve rounds actually run, and bound flips made across them. `0` on a solve
    /// whose phase 1 never entered the loop — the non-vacuity discriminator against a timer that
    /// fires where no abandon happened.
    /// **spurious-work probe.** The synthetic subproblem's primal state AS THE LOOP FINDS IT:
    /// how many basic variables sit outside their *synthetic* box at entry to `dual_phase2`, and the
    /// largest violation. The entry comment predicts zero of both — `x_B = 0` inside every synthetic
    /// box — so a large count is the stale-`x_B` mechanism (H1) and a count at the tolerance
    /// boundary is the degenerate-`[0,0]`-box knife edge (H2a). Violation SCALE is what separates
    /// them, which is why the max is carried and not just the count.
    #[cfg(feature = "iter-profile")]
    pub(super) p1sw_entry_infeas: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1sw_entry_infeas_max: std::cell::Cell<f64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_rounds: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pub(super) p1bf_flips: std::cell::Cell<u64>,
    /// **bound-flip post-handoff non-convergence budget.** When `Some(cap)`, the simplex loops
    /// treat `iters >= cap` as a resource limit *in addition to* the user's [`Options::max_iters`]
    /// — an **internal** early-abandon budget armed only around the bound-flip true-bounds
    /// `dual_phase2` (the post-handoff loop). On some severely primal-degenerate LPs (assignment /
    /// QAP roots — `qap10`, `sct2`, `neos-5107597-kakapo`) the bound-restore injects a large primal
    /// infeasibility that loop degenerate-grinds without converging, while the robust cost-shifting
    /// phase 1 solves the same LP in far fewer iterations. Tripping this budget abandons bound-flip
    /// *early* (before the user's cap / wall deadline is spent) so the [`run`](Solver::run)
    /// dispatch can fall back to cost-shift with a fair budget. `None` everywhere else, so the
    /// default path is unchanged.
    // **bound-flip post-handoff non-convergence budget.** When `Some(cap)`, the simplex loops
    // treat `iters >= cap` as a resource limit *in addition to* the user's [`Options::max_iters`] —
    // an **internal** early-abandon budget armed only around the bound-flip true-bounds `dual_phase2`
    // (the post-handoff loop). On some severely primal-degenerate LPs (assignment / QAP roots —
    // `qap10`, `sct2`, `neos-5107597-kakapo`) the bound-restore injects a large primal infeasibility
    // that loop degenerate-grinds without converging, while the robust cost-shifting phase 1
    // solves the same LP in far fewer iterations. Tripping this budget abandons bound-flip *early*
    // (before the user's cap / wall deadline is spent) so the [`run`](Solver::run) dispatch can fall
    // back to cost-shift with a fair budget. `None` everywhere else (the entire broad-9, where
    // bound-flip converges far below the budget), so the carry path is unchanged.
    pub(super) bound_flip_handoff_cap: Option<u64>,
    /// **post-handoff pace check**
    /// ([`Options::phase1_pace_check`](super::Options::phase1_pace_check)). Armed alongside
    /// [`bound_flip_handoff_cap`](Self::bound_flip_handoff_cap): `pace_armed_at` is the
    /// `core.iters` reading when the window was armed, `pace_samples` the basic-value
    /// primal-infeasibility counts sampled every `PACE_CHECK_PERIOD` committed pivots since
    /// (cleared at every arm). Both idle (`0` / empty) when the option is off or outside the
    /// post-handoff loop — the census scan never runs there, so the default path pays one bool test
    /// per commit.
    // **post-handoff pace check** ([`Options::phase1_pace_check`](super::Options::phase1_pace_check)).
    // Armed alongside [`bound_flip_handoff_cap`](Self::bound_flip_handoff_cap): `pace_armed_at` is
    // the `core.iters` reading when the window was armed, `pace_samples` the basic-value
    // primal-infeasibility counts sampled every `PACE_CHECK_PERIOD` committed pivots since (cleared
    // at every arm). Both idle (`0` / empty) when the option is off or outside the post-handoff
    // loop — the census scan never runs there, so the carry path pays one bool test per commit.
    pub(super) pace_armed_at: u64,
    pub(super) pace_samples: Vec<u32>,
    /// Consecutive judged samples reading "cannot finish" — the trip needs `PACE_CHECK_STREAK` of
    /// them in a row (transient census rises heal; a grinder's deficit persists). Reset on arm and
    /// on any good sample.
    pub(super) pace_bad_streak: u32,
    /// **peak-armed window state**: the running census peak and the post-handoff pivot at
    /// which it last rose. Under `Options::phase1_pace_peak_arming` the judged region opens
    /// `PACE_CHECK_WINDOW_PEAK` pivots after the peak stops rising (the injection's observable
    /// end); a mid-loop rise moves the peak forward and judgment self-postpones. Reset on arm.
    pub(super) pace_peak: u32,
    pub(super) pace_peak_at: u64,
    /// **firing counter.** The post-handoff pivot count at which the pace check tripped the abandon
    /// cap (`0` = never tripped). Surfaced as `stats.pace_check_trip_iter`: `> 0` on a grinding
    /// model with the check on, `0` with it off.
    // **non-vacuity observable.** The post-handoff pivot count at which the pace check
    // tripped the abandon cap (`0` = never tripped). Surfaced as `stats.pace_check_trip_iter`:
    // `> 0` in the lever arm on a grinding cell, `0` in the carry arm on the same cell.
    pub(super) pace_check_trip_iter: u64,
    /// **Cold-start dual-infeasibility census** (`Solver::phase1_coldstart_census`): at the
    /// all-logical basis `y = 0`, so `d̄_j = c_j` — the wrong-signed nonbasic structurals split
    /// into those a bound flip fixes for free (a finite opposite bound) and those only a cost shift
    /// or an artificial bound can reach (one-sided / free). The share of the latter separates the
    /// models where the shifted-cost phase 1 lands next to the true optimum (a handful of shifted
    /// columns, a short primal cleanup) from those where its post-strip primal cleanup grinds (many
    /// zero-cost one-sided columns). Read once per solve, before phase 1; surfaced as
    /// `stats.phase1_coldstart_flippable` / `stats.phase1_coldstart_shiftable`.
    // **Cold-start dual-infeasibility census** (`Solver::phase1_coldstart_census`): at the
    // all-logical basis `y = 0`, so `d̄_j = c_j` — the wrong-signed nonbasic structurals split into
    // those a bound flip fixes for free (a finite opposite bound) and those only a cost shift or an
    // artificial bound can reach (one-sided / free). The share of the latter is what separates
    // the cells where the shifted-cost phase 1 lands next to the true optimum (a handful of
    // shifted columns, a short primal cleanup: neos-662469) from those where its post-strip primal
    // cleanup grinds (mcsched's 1263 zero-cost one-sided columns). Read once per solve,
    // before phase 1; surfaced as `stats.phase1_coldstart_flippable` /
    // `stats.phase1_coldstart_shiftable`.
    pub(super) phase1_coldstart_flippable: u64,
    pub(super) phase1_coldstart_shiftable: u64,
    /// **`Options::phase1_auto_shift_share` firing observable** — `true` iff the route sent this
    /// solve to the cost-shift phase 1 instead of the default bound-flip phase 1. Surfaced as
    /// `stats.phase1_routed_costshift`.
    // **`Options::phase1_auto_shift_share` firing observable** — `true` iff the route sent this
    // solve to the cost-shift phase 1 instead of the bound-flip carry. Surfaced as
    // `stats.phase1_routed_costshift`.
    pub(super) phase1_routed_costshift: bool,
    /// **safeguard.** True immediately after a from-scratch refactorize while the dual loop has
    /// taken **no** pivot since — i.e. the basic values / reduced costs the no-entering branch sees
    /// are exact, not eta-chain-drifted. The dual ratio test's "no eligible entering" is only allowed
    /// to *conclude* anything (declare Infeasible, or taboo and continue) on this fresh data; on
    /// drifted data it first forces a fresh refactorize and retries.
    /// Cleared by any successful pivot (an `apply_step` adds an eta, so the basis is no longer fresh).
    pub(super) dual_fresh_factors: bool,
    /// **safeguard.** Leaving rows whose reconstructed Farkas ray **failed** the
    /// [`farkas_ray_is_valid`] infeasibility proof on the current fresh basis (the same taboo
    /// HiGHS keeps for a failed proof). The dual leaving-row chooser skips these so a spurious
    /// no-entering can't be re-picked, and the solve continues on a different infeasible row. Length
    /// `m`, all `false` off the dual path; cleared on any successful pivot (the basis changed, so a
    /// prior pass's proof no longer applies).
    pub(super) dual_taboo_rows: Vec<bool>,
    /// **CHUZR candidate set** — ascending row indices **possibly** primal-infeasible since
    /// the last rebuild (a *superset* of the truly infeasible rows: any row whose `x_B`/frame was
    /// touched joins without a predicate evaluation; the scan re-checks the sweep's own predicate
    /// per member and compacts healed rows in place). Scanned instead of the full `0..m` sweep by
    /// [`dual_choose_leaving`](Solver::dual_choose_leaving) when
    /// [`chuzr_set_enabled`](Self::chuzr_set_enabled) — HiGHS's maintained candidate index
    /// idea, stored as a **row bitset** (`⌈m/64⌉` words): touch = set a bit (O(1), no sorted
    /// insert), scan = word-walk via `trailing_zeros` (ascending for free), heal = clear the
    /// bit in place. Ascending order + the exact predicate reproduce the sweep's strict-`>`
    /// argmax tie-break, so the set arm is **byte-identical** to the sweep. Empty off the dual
    /// path / when disabled.
    pub(super) chuzr_bits: Vec<u64>,
    /// **v3 (the fused violation cache — the same full signed-gap form HiGHS keeps of its own infeasibility measure).**
    /// One **signed bound gap** per row, refreshed at every x_B/frame write site with the sweep's
    /// exact expressions: `d = lo[b]−x` when `below > feas` (the sweep's priority), else
    /// `d = hi[b]−x` when `above > feas`, else `0.0`. CHUZR derives the sweep's exact triple from
    /// `d` alone (`at` from the sign, `viol = |d|`, `delta = d`; DSE score `d·d/w`) — no
    /// `basis/x/lo/hi` loads at scan time, and the derivation stays byte-identical (IEEE negation
    /// is exact, so `|hi−x| ≡ x−hi` bitwise). Length `m` when armed; `0.0` elsewhere.
    pub(super) chuzr_viol: Vec<f64>,
    /// The [`SimplexCore::xb_epoch`] this set was built against; mismatch ⇒ rebuild
    /// (`u64::MAX` = never built).
    pub(super) chuzr_set_epoch: u64,
    /// Resolved once at construction: `Options::slipstream_candidate_set && Driver::Dual`. Gates the apply_step
    /// touches and the CHUZR candidate set together — `false` is byte-for-byte the default.
    // Resolved once at construction: `Options::slipstream_candidate_set && Driver::Dual`. Gates the
    // apply_step touches and the CHUZR set arm together — `false` is the byte-for-byte carry.
    pub(super) chuzr_set_enabled: bool,
    /// **the merit-cutoff CHUZR list** ([`Options::row_choice_cutoff_list`]), resolved once at
    /// construction with the dual driver. Yields to an explicitly armed candidate set (the
    /// slipstream member keeps its pins); otherwise the shape the choice runs on.
    pub(super) chuzr_list_enabled: bool,
    /// The list proper: row indices whose merit reached [`chuzr_cutoff`](Self::chuzr_cutoff) at
    /// the last rebuild or at a later touch. Unordered; compacted in place by the scan.
    pub(super) chuzr_list: Vec<u32>,
    /// Per-row state for the list: `CHUZR_IN_LIST` (a member) and `CHUZR_DIRTY` (touched since
    /// the last choice, queued on [`chuzr_dirty`](Self::chuzr_dirty)). Length `m` when armed.
    pub(super) chuzr_list_mark: Vec<u8>,
    /// The rows [`chuzr_note_row`](Solver::chuzr_note_row) saw since the last choice — drained
    /// against the cutoff before the next scan. Bounded by `m` (the mark dedupes).
    pub(super) chuzr_dirty: Vec<u32>,
    /// Lean list ([`Options::row_choice_lean_list`]): the positive-edge band's compatible rows as
    /// `(merit, row)`, merit descending, walked by the scan only while the stored merit reaches
    /// `psi` times the list's best; the rows tied at the cutoff (a rebuild's scratch); and the
    /// infeasible rows' `(merit, row)` pairs a refresh sweeps (kept for capacity).
    pub(super) chuzr_reserve: Vec<(f64, u32)>,
    pub(super) chuzr_tied: Vec<u32>,
    pub(super) chuzr_order: Vec<(f64, u32)>,
    /// The merit below which a row is not on the list. `0.0` when every infeasible row is (fewer
    /// than the sparse threshold were infeasible at the rebuild).
    pub(super) chuzr_cutoff: f64,
    /// The last rebuild found more than a fifth of the rows at or above the cutoff: the sweep
    /// runs until the next rebuild.
    pub(super) chuzr_list_dense: bool,
    /// Running density of the entering column's support (the fold's touched share of `m`, the
    /// field's 0.05 running average), read at a rebuild: dense columns make the list's
    /// `O(touched)` maintenance an `O(m)` pass with a queue on top, so the sweep runs instead.
    pub(super) chuzr_col_density: f64,
    /// Bumped at every **wholesale** rewrite of a merit-side input other than `x_B` — an exact
    /// DSE recompute, a Devex framework reset, a unit reset, a positive-edge partition refresh —
    /// the list's second staleness signal beside `xb_epoch`. A per-pivot weight update queues its
    /// rows through `chuzr_touch_row` instead.
    pub(super) chuzr_weights_epoch: u64,
    /// The [`chuzr_weights_epoch`](Self::chuzr_weights_epoch) the list was built against.
    pub(super) chuzr_list_weights_epoch: u64,
    /// How many choices the list arm made (guard-only: `0` off the arm). Surfaced on
    /// [`Solution::chuzr_list_scans`].
    pub(super) chuzr_list_scans: u64,
    /// How many times the list was rebuilt from all rows, and how many of those set a positive
    /// cutoff (the mechanism proper, as opposed to the exact-infeasible-set fallback).
    pub(super) chuzr_list_rebuilds: u64,
    pub(super) chuzr_list_cutoff_rebuilds: u64,
    /// Lean list: epoch changes served by a refresh under the current cutoff.
    pub(super) chuzr_list_refreshes: u64,
    /// How many CHUZR scans ran on the candidate set (guard-only firing counter: `0` whenever the
    /// option is off). Surfaced on [`Solution::chuzr_set_scans`].
    // How many CHUZR scans ran on the set arm (the gate's guard-only non-vacuity
    // observable: `0` whenever the lever is off). Surfaced on [`Solution::chuzr_set_scans`].
    pub(super) chuzr_set_scans: u64,
    /// **the violation cache is live.** `chuzr_set_enabled || chuzr_sweep_maintained`, resolved
    /// once at construction: gates every `x_B` touch site's
    /// [`chuzr_note_row`](Solver::chuzr_note_row) call, so [`chuzr_viol`](Self::chuzr_viol) is
    /// current for whichever CHUZR form reads it. `false` is byte-for-byte the plain sweep: no
    /// touch site does any work.
    // **the violation cache is live.** `chuzr_set_enabled || chuzr_sweep_maintained`, resolved
    // once at construction: gates every `x_B` touch site's [`chuzr_note_row`](Solver::chuzr_note_row)
    // call, so [`chuzr_viol`](Self::chuzr_viol) is current for whichever CHUZR arm reads it.
    // `false` is the byte-for-byte carry: no touch site does any work.
    pub(super) chuzr_viol_enabled: bool,
    /// **the maintained full-scan sweep** ([`ChuzrSweep::Maintained`](super::ChuzrSweep::Maintained)),
    /// resolved once at construction with the dual driver. Read by
    /// [`dual_choose_leaving`](Solver::dual_choose_leaving) only when the candidate-set arm is not
    /// engaged: the sweep then reads `chuzr_viol` beside the edge weight instead of gathering
    /// `basis/x/lo/hi` per row.
    pub(super) chuzr_sweep_maintained: bool,
    /// **the gap maintenance rides the dense `x_B` folds.** `chuzr_sweep_maintained &&
    /// !chuzr_set_enabled`, resolved once: the apply-step and BFRT dense folds re-derive each
    /// row's signed gap in the same pass that writes its value (no second walk of the column, no
    /// re-gather of `basis/x/lo/hi`, no bitset), and the separate `chuzr_note_row` pass is skipped
    /// for those folds. The candidate-set member keeps its own separate pass untouched.
    pub(super) chuzr_gap_fused: bool,
    /// How many CHUZR scans ran on the maintained sweep (guard-only firing counter: `0` whenever it
    /// is off). Surfaced on [`Solution::chuzr_maintained_scans`].
    // How many CHUZR scans ran on the maintained sweep (the gate's guard-only non-vacuity
    // observable: `0` whenever the arm is off). Surfaced on [`Solution::chuzr_maintained_scans`].
    pub(super) chuzr_maintained_scans: u64,
    /// How many maintained-sweep scans found their winner **masked** (a taboo or
    /// cycle-taboo row) and fell back to the per-row-checked scan — the hoisted taboo test's own
    /// observable. Surfaced on [`Solution::chuzr_taboo_rescans`].
    pub(super) chuzr_taboo_rescans: u64,
    /// **visited-basis taboo — the deterministic anti-cycling backstop.** Incremental,
    /// order-independent hash of the **basic column set** (`{ basis[i] }`), maintained in O(1) per
    /// pivot: XORing each column's [`column_hash`] in on entry and out on exit (XOR is self-inverse,
    /// so a swap is one `hash ^= h(leaving) ^ h(entering)`). A *set* hash, not a sequence hash — a
    /// revisited basis is the same set of basic columns regardless of which row each landed in, which
    /// is exactly the cycle signal. Seeded from the starting basis; rebuilt on every from-scratch
    /// refactorize ([`rehash_basis`](Solver::rehash_basis)) so it can never drift from `basis`. `0` and
    /// unused off the dual path.
    pub(super) dual_basis_hash: u64,
    /// The set of basis-set hashes the dual loop has **visited** since the last clear,
    /// the same visited-basis anti-cycling device HiGHS keeps (Gill, Murray, Saunders & Wright 1989).
    /// A prospective basis whose hash is already present has been seen
    /// before — a candidate cycle. Wiped on every from-scratch refactorize / phase change (the eta
    /// chain that produced those bases is gone), bounding its size the same way HiGHS bounds its own.
    /// Empty and unused off the dual path.
    pub(super) dual_visited_bases: std::collections::HashSet<u64>,
    /// The iteration at which the dual loop last *detected a revisited basis*. A lone
    /// revisit is tolerated (it can be a benign degenerate touch); only a revisit on the **immediately
    /// following** iteration (`iters == dual_last_cycle_iter + 1`) is treated as a live cycle and trips
    /// the taboo — the same back-to-back-revisit discriminator HiGHS uses that separates a
    /// converging degenerate solve (occasional revisits) from a storming one (back-to-back revisits).
    /// `None` until the first revisit.
    pub(super) dual_last_cycle_iter: Option<u64>,
    /// The cycle-breaking taboo mask: rows the visited-basis detector has flagged this pass
    /// as part of a live cycle. Skipped by [`dual_choose_leaving`](Solver::dual_choose_leaving) alongside
    /// the [`dual_taboo_rows`](Self::dual_taboo_rows) so the offending leaving row cannot be
    /// re-selected — forcing the pricer onto a different row and breaking the cycle. Distinct from the
    /// mask (which tracks spurious Farkas rays and is cleared on refactorize): the cycle taboo is
    /// set *after* the forced refactorize so it survives it, then cleared on the next committed pivot
    /// (a one-iteration mask, the same point HiGHS clears its own). Length `m`, all `false` off the
    /// dual path.
    pub(super) dual_cycle_taboo: Vec<bool>,
    /// **diagnostic.** How many times the visited-basis detector tripped (a live cycle detected
    /// ⇒ row tabooed + forced refactorize). Surfaced on [`Solution::dual_cycle_breaks`]; a gate asserts
    /// it stays `0` on a non-degenerate solve and fires on `degen3`/`greenbea` under DSE. Diagnostics
    /// only — it never changes the optimum, only whether the loop escapes a cycle deterministically.
    pub(super) dual_cycle_breaks: u64,
    /// **degeneracy characterization (feature `stats`).** Committed phase-2 pivots whose
    /// entering column was already at zero reduced cost (`|d̄_q| ≤ feasibility_tol`) — a **zero dual
    /// step**. A dual pivot's objective progress is `|d̄_q| · t`, so this and
    /// [`zero_primal_step_pivots`](Self::zero_primal_step_pivots) are the two independent ways a
    /// pivot can make none: this one is dual degeneracy (tied or flat objective data), the other is
    /// primal degeneracy (tied right-hand sides, redundant rows). Measurement only — recorded from
    /// the reduced cost the ratio test already read, so no scan is added at any width, and the whole
    /// thing compiles out of a default release build.
    #[cfg(feature = "stats")]
    pub(super) degenerate_dual_pivots: u64,
    /// Committed phase-2 pivots whose primal step length `t` was zero — the entering
    /// variable joins the basis without moving. The primal-degeneracy half of the pair above; see
    /// [`degenerate_dual_pivots`](Self::degenerate_dual_pivots). Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) zero_primal_step_pivots: u64,
    /// **Census of the recompute-time repairs' magnitudes** (feature `stats`): wrong-signed
    /// reduced costs at a recompute, bucketed by |d̄| — `(tol, 1e-6]`, `(1e-6, 1e-5]`,
    /// `(1e-5, 1e-4]`, `> 1e-4` — and the largest seen. Says whether the repairs undo a cost
    /// perturbation of ~1e-6 or catch a real drift. Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub(super) recompute_wrongsign_buckets: [u64; 4],
    #[cfg(feature = "stats")]
    pub(super) recompute_wrongsign_max: f64,
    /// **Maintained dual reduced costs** `d̄_k = c_k − yᵀ a_k`, length `ntot` (empty off the
    /// dual path — the primal never reads it). Instead of recomputing the duals `y = B⁻ᵀ c_B` by a
    /// **dense** cost-BTRAN every dual iteration (dense input `c_B`, so hyper-sparsity can't help),
    /// the dual loop updates `d̄` per pivot from the pivotal row it already computed for the ratio
    /// test: `delta = d̄_q/α_pq`, `d̄_j ← d̄_j − delta·α_pj`, `d̄_q = 0`, `d̄_leaving = −delta`
    /// (exact for basic `j`: their `α_pj` is 0 by `B⁻¹a_j = e_i`). Maintained values accumulate
    /// round-off across an eta chain, so they are recomputed **fresh at every from-scratch
    /// refactorize** ([`dual_d_valid`](Self::dual_d_valid)) — the same drift policy as `x_B`, and
    /// what keeps the fresh-data contract intact (a post-refactorize retry re-prices on exact
    /// reduced costs).
    pub(super) dual_d: Vec<f64>,
    /// False whenever [`dual_d`](Self::dual_d) may be stale (startup, or any from-scratch
    /// refactorize since the last recompute); the dual loop recomputes-and-sets at its top.
    pub(super) dual_d_valid: bool,
    /// **Relative small-pivot rejections** ([`DualRatioConfig::small_pivot_rel`]): how many ratio
    /// tests refused their chosen pivot as below `rel · max|α_p·|` and re-selected with the floor
    /// raised. The mechanism's firing observable — zero on a solve whose every chosen pivot is a
    /// genuine row entry. A `Cell` because the ratio tests take `&self`. Declared LAST, with the
    /// scratch below: inserting cold fields mid-struct shifts every hot field after them across
    /// cache lines (measured as a ~0.5 % two-binary tax on identical pivot paths).
    pub(super) small_pivot_rejects: std::cell::Cell<u64>,
    /// **Pivots refused as below their entering column's resolution**
    /// ([`unresolved_pivot_bar`](Solver::unresolved_pivot_bar)): ratio-test picks whose pivot
    /// element was at most `2⁸` machine epsilons of the column's largest entry.
    pub(super) unresolved_pivot_rejects: u64,
    /// Per-call scratch for the relative floor: the raised admission floor a retry pass reads
    /// (`0.0` outside a retry). Not solve state — rewritten by every refusal.
    pub(super) pivot_floor: std::cell::Cell<f64>,
    /// **Crossing-cap firing observable** — candidates the dual ratio test budgeted below a full
    /// tolerance because they had already crossed their sign (`DualRatioConfig::crossing_cap`).
    /// `0` by construction with the cap off. A `Cell` because the ratio test runs on `&self`.
    pub(super) crossing_cap_clamps: std::cell::Cell<u64>,
    /// BFRT calls whose first-group absorption stop was decided before the heap
    /// ([`DualRatioConfig::absorb_first_group_before_sort`]).
    pub(super) bfrt_g1_absorb_skips: std::cell::Cell<u64>,
    pub(super) crossing_cap_wide_ties: std::cell::Cell<u64>,
    pub(super) absorbed_crossings: u64,
    /// Absorption passes that walked the sparse update's collected candidates instead of the
    /// whole touched support ([`DualConfig::absorb_collect_sparse`]).
    pub(super) absorb_sparse_candidate_walks: u64,
    /// The absorption's storm gate (`AbsorbGate::AfterStorm`): latched once a recompute has
    /// flipped more boxed columns than the pivots since the previous recompute, and the pivot
    /// it latched at. Algorithm state — the pass reads it — so never gated out.
    pub(super) absorb_armed: bool,
    pub(super) absorb_armed_at: Option<u64>,
    /// The pivot count at the last from-scratch recompute's repair, so the next repair can size
    /// its flips against the pivots that produced them.
    pub(super) recompute_at_iters: u64,
    /// `DualConfig::absorb_once`: which columns have been absorbed since the last from-scratch
    /// recompute (sized on first use, cleared at every recompute repair), and how many
    /// crossings were left standing for the recompute because their column already had been.
    pub(super) absorbed_in_interval: Vec<bool>,
    pub(super) absorb_once_deferred: u64,
    /// `DualConfig::absorb_bounded`: the shift the absorption has recorded per column since the
    /// last strip (sized on first use, cleared with `perturb`), and the crossings left standing
    /// because their column's accumulated shift had reached the tolerance.
    pub(super) absorbed_shift: Vec<f64>,
    pub(super) absorb_bounded_deferred: u64,
    /// Columns the reduced-cost update saw land inside the optimality tolerance, collected in
    /// its own walk so the absorption does not need a second one. `dj != 0.0 && |dj| <= opt` holds
    /// under every `NonbasicAt` variant of the crossing test, so this is a superset of what the
    /// absorption absorbs and filtering on it changes nothing it decides. Valid only for the pivot
    /// that filled it — `absorb_candidates_valid` says whether that happened, since the update
    /// returns early on a zero dual step and then collects nothing.
    pub(super) absorb_candidates: Vec<u32>,
    pub(super) absorb_candidates_valid: bool,
    /// `absorb_collect_sparse`: the update's last dual step was zero — no reduced cost moved, so
    /// the absorption walks the standing candidates instead of the support.
    pub(super) absorb_zero_step: bool,
    /// `absorb_collect_sparse`: the columns whose reduced cost may be a standing crossing the
    /// per-pivot update has not re-tested — every nonbasic candidate at the last from-scratch
    /// recompute, plus each pivot's flipped columns and its leaving variable; pruned to the
    /// still-candidates on every walk.
    pub(super) absorb_standing: Vec<u32>,
    /// `absorb_collect_sparse`: one byte a column, `1` while the column is on
    /// [`absorb_standing`](Self::absorb_standing) — the list is a set, and the sparse zero-step
    /// walk tests the touched support against it.
    pub(super) absorb_standing_mark: Vec<u8>,
    /// Absorption passes on a zero dual step that walked the standing candidates instead of the
    /// support ([`DualConfig::absorb_collect_sparse`]).
    pub(super) absorb_standing_walks: u64,
    /// Measurement (feature `stats`): the first from-scratch recompute's flips and the pivots
    /// that produced them — what an earlier storm signature would have to read.
    #[cfg(feature = "stats")]
    pub(super) first_recompute_flips: u64,
    #[cfg(feature = "stats")]
    pub(super) first_recompute_iters: u64,
    #[cfg(feature = "stats")]
    pub(super) first_recompute_seen: bool,
    /// **The small-pivot floor's last-resort relaxation.** Latched once, and only from
    /// [`dual_recheck_feasibility`](Solver::dual_recheck_feasibility)'s give-up branch: the dual
    /// has fresh data, is primal-infeasible, and every infeasible row is tabooed because its ray
    /// failed its proof. The floor is a numerical safeguard, and refusing a small pivot there
    /// turns "take this tiny pivot" into "no entering ⇒ bogus ray ⇒ taboo"; on `vol1` with
    /// presolve off that tabooed every infeasible row and returned an UNATTRIBUTED non-answer at
    /// 614 iterations, where the same solve without the floor proves Infeasible in 720.
    ///
    /// Once latched, [`small_pivot_bar`](Solver::small_pivot_bar) admits every pivot for the rest
    /// of the solve. Reaching the latch means the alternative was stopping with no answer, so it
    /// can only turn a non-answer into an answer or into the same stop one pass later; the
    /// iteration and time caps bound whatever follows. Declared LAST with the cold fields above.
    pub(super) small_pivot_relaxed: std::cell::Cell<bool>,
}

impl DualSimplex {
    /// Every edge weight was just rewritten wholesale — an exact recompute, a framework reset, a
    /// unit reset. The merit-cutoff CHUZR list reads this beside `xb_epoch` and rebuilds at its
    /// next choice. Nothing else reads it; a bump on an unarmed solve costs one add.
    #[inline]
    pub(super) fn note_weights_rewritten(&mut self) {
        self.chuzr_weights_epoch = self.chuzr_weights_epoch.wrapping_add(1);
    }
}
