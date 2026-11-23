//! The result of an LP solve: a [`Status`] and, when optimal, the primal solution.
//!
//! Mirrors the node contract of [`lp einheit`](crate), the LP solver called at every node of the
//! search: the optimal value (node dual bound), the primal point (for branching), and a status that
//! distinguishes a proven `Infeasible` / `Unbounded` from "no answer within limits"
//! (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)).

/// Terminal status of an LP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Solved to a proven optimum within tolerances.
    Optimal,
    /// Proven to have no feasible point.
    Infeasible,
    /// Feasible but the objective is unbounded in the optimization direction.
    Unbounded,
    /// The iteration cap was hit before a conclusion (not a proof of anything).
    IterationLimit,
}

impl Status {
    /// Lower-case wire name, used by the CLI and the benchmark adapter.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
            Status::Unbounded => "unbounded",
            Status::IterationLimit => "iteration_limit",
        }
    }
}

/// **Why a solve stopped without concluding**.
///
/// [`Status::IterationLimit`] is the single "did not finish" wire status, and it is reported for
/// four quite different endings — only one of which is an iteration limit. That cost real
/// diagnostic time on, where `pilot87` reported an iteration limit having used 337k of a
/// 5,000,000 iteration budget and 215 s of a 600 s deadline: **neither limit was reached**, and the
/// status said one was. The project soul asks that when the solver cannot prove something it says so
/// plainly; a numerical give-up dressed as budget exhaustion is not plain.
///
/// The wire status is deliberately **unchanged** — it is a shipped contract (`einheit-py` documents
/// and tests exactly four values, and the benchmark harness buckets on it), so the reason rides
/// *beside* it rather than widening the enum.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The solve concluded — [`Status::Optimal`], [`Infeasible`](Status::Infeasible) or
    /// [`Unbounded`](Status::Unbounded). Not a stop reason so much as the absence of one.
    Concluded,
    /// `iters >= max_iters`: the user's iteration cap, the only ending the status names correctly.
    IterationCap,
    /// The wall deadline (`--time-limit`) expired.
    TimeLimit,
    /// An **unrepairable singular basis** — a numerical failure, not a budget. The solver exits
    /// rather than solving on garbage (`reopt.rs`, `driver.rs`, `primal.rs`), which is right;
    /// calling it an iteration limit was not.
    SingularBasis,
    /// The **internal early-abandon** budget tripped (`bound_flip_handoff_cap`) — the
    /// bound-flip post-handoff loop gave up early so the cost-shift fallback could have a fair
    /// budget.
    EarlyAbandon,
    /// **A warm child's steepest-edge τ solve measured too costly** (`Options::reopt_tau_guard`):
    /// the persistent handle's child, priced on the parent's inherited steepest-edge weights, read
    /// its `τ = B⁻¹ρ` FTRAN as unaffordable by the abandonment switch's affordability criterion
    /// sustained over its first pivots, and stopped so the handle could re-enter the same node on a
    /// fresh Devex framework. A decision, not a failure — the handle reports it as
    /// `Solution::reopt_tau_abort` on the re-entry it then returns.
    // **A warm child's steepest-edge τ solve measured too costly** (`Options::reopt_tau_guard`):
    // the persistent handle's child, priced on the parent's inherited steepest-edge weights, read
    // its `τ = B⁻¹ρ` FTRAN as unaffordable by the field's own criterion sustained over its first
    // pivots, and stopped so the handle could re-enter the same node on a fresh Devex
    // framework. A decision, not a failure — the handle reports it as
    // `Solution::reopt_tau_abort` on the re-entry it then returns.
    TauCostAbort,
    /// **The returned point failed the final feasibility audit**: a loop concluded `Optimal`, but
    /// the point it hands back violates a column bound or a row of the model at the engine
    /// tolerance — a numerical failure the solve did not see. The status is downgraded to
    /// [`Status::IterationLimit`] rather than lie; the point is still returned.
    // **The returned point failed the final feasibility audit**: a loop concluded
    // `Optimal`, but the point it hands back violates a column bound or a row of the model at the
    // engine tolerance — a numerical failure the solve did not see (dano3mip: the dual carry
    // declared `Optimal 289.57` on a point violating 664 rows, the field reads 576.23). The status
    // is downgraded to [`Status::IterationLimit`] rather than lie; the point is still returned.
    InfeasiblePoint,
    /// **The factorization was rebuilt on most pivots**: over a window of
    /// [`REFACTOR_CHURN_WINDOW`](crate::lp::simplex::REFACTOR_CHURN_WINDOW) dual pivots it was
    /// rebuilt on at least one in [`REFACTOR_CHURN_EVERY`](crate::lp::simplex::REFACTOR_CHURN_EVERY),
    /// each rebuild triggered by the loop's own numerical checks. A healthy solve rebuilds a few
    /// times per hundred pivots; this rate means the loop is circling on numerical noise (a
    /// model whose rows span twelve orders of magnitude with scaling off spins so to the iteration
    /// cap), and it stops as a numerical failure instead.
    RefactorChurn,
    /// **A controller asked the solve to stop** ([`Controller`](crate::lp::simplex::Controller)):
    /// the solve ended at its next loop top, as a time limit would.
    /// [`Solution::stopped_by`] names the controller.
    Stopped,
    /// Stopped for a reason none of the above explains.
    ///
    /// Deliberately a value rather than a fallback to [`IterationCap`](StopReason::IterationCap):
    /// an unattributed exit is a **finding**, and silently labelling it as a budget is exactly the
    /// mistake this enum exists to stop. If this shows up, the exit came from a path the reason
    /// derivation does not know about.
    Unattributed,
}

impl StopReason {
    /// Lower-case wire name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Concluded => "concluded",
            StopReason::IterationCap => "iteration_cap",
            StopReason::TimeLimit => "time_limit",
            StopReason::SingularBasis => "singular_basis",
            StopReason::EarlyAbandon => "early_abandon",
            StopReason::TauCostAbort => "tau_cost_abort",
            StopReason::InfeasiblePoint => "infeasible_point",
            StopReason::RefactorChurn => "refactor_churn",
            StopReason::Stopped => "stopped",
            StopReason::Unattributed => "unattributed",
        }
    }

    /// Human phrasing for the CLI's status line.
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            StopReason::Concluded => "concluded",
            StopReason::IterationCap => "iteration cap reached",
            StopReason::TimeLimit => "time limit reached",
            StopReason::SingularBasis => "unrepairable singular basis — a numerical failure",
            StopReason::EarlyAbandon => "internal early-abandon budget ",
            StopReason::TauCostAbort => {
                "warm child's steepest-edge τ solve measured too costly — re-entered on Devex"
            }
            StopReason::InfeasiblePoint => {
                "returned point failed the feasibility audit — a numerical failure, not an optimum"
            }
            StopReason::RefactorChurn => {
                "the factorization was rebuilt on most pivots — a numerical failure"
            }
            StopReason::Stopped => "stopped by a controller",
            StopReason::Unattributed => "UNATTRIBUTED — no known limit explains this exit",
        }
    }
}

/// Per-variable basis status at termination — the complete warm-start state a
/// branch-and-bound node needs to restore a parent basis (surface 3, feeding).
/// The portable vertex spec of the LP↔B&B contract: it round-trips
/// `Solution` → warm-start unchanged. Flat (no nested enums) so the MILP layer can store it
/// densely (~2 bits/var if it packs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasisStatus {
    /// In the basis (its row assignment is in [`Solution::basic_vars`]).
    Basic,
    /// Nonbasic at its lower bound.
    NonbasicLower,
    /// Nonbasic at its upper bound.
    NonbasicUpper,
    /// Nonbasic free variable (both bounds infinite), parked at value 0.
    NonbasicFree,
}

/// The form a warm child on the persistent handle was re-solved in (`Options::reopt_dual_form`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReoptForm {
    /// The model as given: the dual simplex from the parent's basis.
    Primal,
    /// The model's LP dual: the parent's basis carried onto the dual form, the child a primal
    /// simplex phase 2 on a basis of `n` rows; every count on the solution is the dual form's.
    Dual,
}

/// **How the node-shape selector routed this solve.** Surfaced on [`Solution::node_shape_route`];
/// the observable of [`method_by_shape`](crate::lp::simplex::Options::method_by_shape). `Off`
/// when the selector was not armed (the shipped default); `Carry` / `Crash` name which whole
/// configuration the detector chose when it was. The correctness test reads it two ways: `Crash`
/// must fire on network-like fixtures, and it must be `Carry` on every non-network shape.
// **increment 2 — how the node-shape selector routed this solve.** Surfaced on
// [`Solution::node_shape_route`]; the non-vacuity / carry-tax observable of
// [`method_by_shape`](crate::lp::simplex::Options::method_by_shape). `Off` when the selector was
// not armed (the shipped default); `Carry` / `Crash` name which whole configuration the detector
// chose when it was. The correctness gate reads it two ways: `Crash` must fire on network-like
// fixtures (non-vacuity), and it MUST be `Carry` on every non-network shape (the carry-tax guard —
// a `Crash` route on a Sprint/Cruise instance would be a false-positive tax).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NodeShapeRoute {
    /// The selector was not armed (`method_by_shape == false`) — the shipped default; the solve ran
    /// whatever composition `Options` named, exactly as before.
    #[default]
    Off,
    /// The selector ran and routed to the **default dual** (the model is not network-like).
    // The selector ran and routed to the **dual carry** (the model is not network-like).
    Carry,
    /// The selector ran and routed to **primal + start-construction crash** (a network-like model).
    Crash,
}

/// Telemetry of one solve **phase**: iterations, wall seconds, and from-scratch
/// refactorizes attributed to that phase. Diagnostics only — the solve is identical whatever
/// these read; the cost is two counter reads and one `Instant` per phase *boundary* (never
/// per-iteration).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseStats {
    /// Simplex iterations spent in this phase.
    pub iters: u64,
    /// Wall-clock seconds spent in this phase.
    pub wall_secs: f64,
    /// From-scratch factorizations during this phase (same choke point as
    /// [`Solution::refactorizes`]).
    pub refactorizes: u64,
}

/// Per-phase breakdown of a solve, keyed by the driver's phase structure. Phases that a driver
/// never enters stay zeroed. The dual driver's post-handoff primal cleanup can dominate a solve,
/// and plain `iters`/`wall` would conflate it with the dual loop.
// Per-phase breakdown of a solve, keyed by the driver's phase structure. Phases that a
// driver never enters stay zeroed. The motivating measurement: the dual driver's post-handoff
// primal cleanup was found to dominate `greenbea` (~68% of wall) while plain
// `iters`/`wall` conflated it with the dual loop.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseBreakdown {
    /// Phase 1 — under the **primal** driver the bound-infeasibility minimization
    /// ([`crate::lp::simplex::Options::driver`]); under the **dual** driver the cost-shifting
    /// dual-feasibility pass (pivot-free, so `iters` is 0 there).
    pub phase1: PhaseStats,
    /// The **dual phase-2 loop** — zeroed under the primal driver.
    pub dual_loop: PhaseStats,
    /// **Primal phase 2** — under the primal driver the main optimization; under the dual driver
    /// the post-handoff cleanup that re-optimizes under the true (un-shifted) costs.
    pub primal2: PhaseStats,
}

/// The outcome of [`crate::lp::simplex::solve`].
#[derive(Debug, Clone)]
pub struct Solution {
    /// What the solve concluded.
    pub status: Status,
    /// **Why** it stopped. Meaningful when [`status`](Self::status) is
    /// [`Status::IterationLimit`], which is reported for four different endings;
    /// [`StopReason::Concluded`] otherwise.
    pub stop_reason: StopReason,
    /// The name of the [`Controller`](crate::lp::simplex::Controller) that stopped the solve, when
    /// [`stop_reason`](Self::stop_reason) is [`StopReason::Stopped`]; `None` otherwise.
    pub stopped_by: Option<String>,
    /// Optimal objective value in the model's original [`crate::lp::Sense`] (meaningful when
    /// [`Status::Optimal`]; `NaN` otherwise).
    pub objective: f64,
    /// Primal values `x`, length `n` (populated when [`Status::Optimal`]).
    pub x: Vec<f64>,
    /// Simplex iterations of the phase-1 strategy that produced this answer, and the count
    /// [`Options::max_iters`](crate::lp::simplex::Options::max_iters) is checked against. When the
    /// bound-flip phase 1 is abandoned and the solve is retried through the cost-shifting phase 1,
    /// this count restarts at zero, so that the retry gets the whole budget; the abandoned
    /// attempt's pivots are in [`phase1_abandoned_iters`](Self::phase1_abandoned_iters), and
    /// [`iters_total`](Self::iters_total) is the sum.
    pub iters: u64,
    /// **The work the solve did, in deterministic units**: one per element each of its passes
    /// reads — a pass over a vector counts its length (its support when it walks only that), a
    /// PRICE the matrix entries it reads, a candidate scan the candidates — plus the
    /// factorization's own count (each solve leg's visited nodes, a dense solve its rows; each
    /// update's eta and spike; each rebuild's factor nonzeros and rows). The same solve reads the
    /// same count on every run, so it stands in for the clock where a decision must not depend on
    /// one: the small-basis route's race (`Options::reopt_dual_form`) prices its rounds by it.
    pub work: u64,
    /// How many **residual-triggered** refactorizes fired during the solve — the conditioning-adaptive
    /// drift trigger (`‖B·col − a_q‖∞ > 1e-7`) rebuilding the factorization, as distinct from
    /// eta-budget / singular-update / startup refactorizes. Diagnostics only (the solve is identical
    /// whatever this is); it lets a test assert the drift trigger demonstrably fired on an
    /// ill-conditioned instance, and feeds the Forrest–Tomlin refactorize-frequency telemetry.
    pub residual_refactorizes: u64,
    /// Refactorizes the periodic `x_B` resync's measured drift asked for (the drift-triggered
    /// rebuild, off by default): each is one rebuild the count budget would otherwise have timed.
    pub drift_refactorizes: u64,
    /// Refactorizes the eta-walk work clock ordered ([`Options::rebuild_work_clock`]); `0` by default.
    ///
    /// [`Options::rebuild_work_clock`]: crate::lp::simplex::Options::rebuild_work_clock
    // Refactorizes the eta-walk work clock ordered ([`Options::rebuild_work_clock`]); `0` on the carry.
    pub work_clock_refactorizes: u64,
    /// Refactorizes the amortized clock ordered ([`Options::rebuild_amortized_clock`]); `0` when it is off.
    ///
    /// [`Options::rebuild_amortized_clock`]: crate::lp::simplex::Options::rebuild_amortized_clock
    pub amortized_clock_refactorizes: u64,
    /// **`Options::pivot_threshold_escalation` firing counter** — how many times the LU's
    /// threshold-pivoting tolerance was escalated on numerical trouble (the α cross-check firing
    /// within a few updates of a rebuild). `0` by default (the tolerance is the fixed 0.1).
    /// Diagnostics only.
    // **`Options::pivot_threshold_escalation` firing observable** — how many times the LU's
    // threshold-pivoting tolerance was escalated on numerical trouble (the α cross-check firing
    // within a few updates of a rebuild; the same escalation HiGHS runs). `0` under the carry
    // (the tolerance is the fixed 0.1). Diagnostics only.
    pub pivot_threshold_escalations: u64,
    /// How many **eta-budget / singular-update** refactorizes fired — a from-scratch rebuild forced
    /// because the product-form (eta) file hit its budget or an update reported a singular pivot,
    /// as distinct from the [residual][Self::residual_refactorizes] and startup paths. This is the
    /// refactorize **frequency** Forrest–Tomlin cuts (it replaces most of these full rebuilds with
    /// cheap in-place U updates), so it is the FT before/after headline. Diagnostics only.
    pub eta_budget_refactorizes: u64,
    /// **Total** from-scratch factorizations over the solve. Counted at the single `refactorize_basis`
    /// choke point, so it is the true total regardless of which trigger fired, and it **partitions**
    /// exactly by **trigger**: `refactorizes == 1 (startup) + residual_refactorizes +
    /// eta_budget_refactorizes + other_refactorizes` — every refactorize has exactly one of those
    /// primary triggers (added the [`other`][Self::other_refactorizes] bucket so the
    /// partition is complete; the named drift/eta triggers are *not* exhaustive — cycle-breaks and
    /// drift-retries also rebuild). [`singular_repairs`][Self::singular_repairs] is **not** a member
    /// of this sum: a repair is an *overlay* on whichever trigger fired (it happens inside
    /// `refactorize_basis`, after the trigger was counted), so it is orthogonal, not a fifth trigger.
    /// The headline number for refactorize-cost / FT-frequency telemetry. Diagnostics only.
    pub refactorizes: u64,
    /// **Peak** base-factor fill `nnz(L) + nnz(U)` over every refactorize this solve (LU-ordering
    /// characterization) — the densest the Markowitz order ever made the triangular factors.
    /// With [`lu_fill_sum`][Self::lu_fill_sum] / `refactorizes` (the mean per-factor fill) this is the
    /// metric for the presolve-on densification (`ganges`/`25fv47`): a sparser reduced matrix that
    /// nonetheless factorizes denser. Excludes the FT eta file. Diagnostics only (read-only sample).
    pub lu_fill_peak: u64,
    /// `nnz(L)+nnz(U)` of the **first** from-scratch factorization — the value the
    /// synthetic refactorize clock compares its eta file against when it starts running.
    ///
    /// Distinct from [`lu_fill_peak`][Self::lu_fill_peak] and
    /// [`lu_fill_sum`][Self::lu_fill_sum] in the way that matters for a learned router: those are
    /// outcomes of the whole solve and move with the clock's own decisions, while this one is
    /// fixed before any decision is taken and is therefore identical across every α arm. That
    /// makes it readable as a **feature** rather than as leakage.
    pub lu_fill_first: u64,
    /// **Sum** of base-factor fill `nnz(L) + nnz(U)` over every refactorize this solve (see
    /// [`lu_fill_peak`][Self::lu_fill_peak]). Mean per-factor fill = `lu_fill_sum / refactorizes`.
    /// Diagnostics only.
    pub lu_fill_sum: u64,
    /// How many **x_B long-chain resyncs** fired — pivots where the eta chain entered the
    /// final `XB_RESYNC_MARGIN` steps before the budget and the basic values were recomputed
    /// from scratch instead of updated incrementally. Distinct from the periodic-64 resync
    /// (which is the cheaper common-case path).
    /// Diagnostics only; non-zero only on budget-constrained or very ill-conditioned solves where
    /// the chain runs long (`greenbea` at eta budget 150 under an alternative pivot
    /// order). A gate asserts this counter is non-zero at budget 150, proving the guard actually
    /// fired (same pattern as the `residual_refactorizes` gate).
    pub xb_resyncs: u64,
    /// **Adaptive long-chain cadence — firing opportunities passed over**
    /// (`Options::resync_margin_adaptive`). `0` under the positional cadence by construction, so the
    /// pair with [`xb_resyncs`](Self::xb_resyncs) is the option's firing counter: armed, their sum
    /// is the number of pivots the positional guard would have resynced on. Diagnostics only.
    // **Adaptive long-chain cadence — firing opportunities passed over**
    // (`Options::resync_margin_adaptive`). `0` under the positional carry by construction, so the pair
    // with [`xb_resyncs`](Self::xb_resyncs) is the lever's firing observable: armed, their sum is
    // the number of pivots the positional guard would have resynced on. Diagnostics only.
    pub xb_adaptive_skips: u64,
    /// **Long-chain resync drift census** (feature `stats`) — what the guard actually replaced.
    /// At every firing the maintained `x_B` is compared against the from-scratch solve *before*
    /// being overwritten; `xb_lc_drift_max` is the largest such difference over the solve and
    /// `xb_lc_drift_buckets` its distribution by decade,
    /// `[≤1e-12, ≤1e-10, ≤1e-9, ≤1e-8, ≤1e-7, >1e-7]`.
    ///
    /// The last bucket is the one that decides whether the guard is load-bearing: a firing whose
    /// drift exceeds the primal feasibility tolerance is one that could have changed a ratio-test
    /// decision. Reading the drift directly beats waiting for it to surface as a wrong answer,
    /// which happens only when it lands on a comparison that flips — a lottery over
    /// equally-valid floating-point streams. Diagnostics only.
    #[cfg(feature = "stats")]
    pub xb_lc_drift_max: f64,
    #[cfg(feature = "stats")]
    pub xb_lc_drift_buckets: [u64; 6],
    /// The same census for the periodic short-chain resync, so the two cadences are comparable.
    #[cfg(feature = "stats")]
    pub xb_pp_drift_max: f64,
    #[cfg(feature = "stats")]
    pub xb_pp_drift_buckets: [u64; 6],
    /// How many pivot commits folded `x_B` over the entering column's armed support instead of the
    /// dense 0..m scan (slipstream member 2, `Options::slipstream_sparse_basic_update`). The arm's non-vacuity
    /// observable: an arm that claims the sparse fold must move this counter. Diagnostics only.
    pub xfold_sparse_folds: u64,
    /// How many **periodic short-chain `x_B` resyncs** fired — the every-`XB_RESYNC_PERIOD`
    /// (compiled 64) from-scratch basic-values recompute off the margin window above. The
    /// `lp.simplex.resync.period.pivots` sweep seam's non-vacuity observable: an arm that claims to change the
    /// cadence must move this counter. Diagnostics only.
    pub xb_periodic_resyncs: u64,
    /// **Adaptive periodic cadence — periodic firing opportunities passed over**
    /// (`Options::resync_period_adaptive`). `0` by default by construction, so the pair with
    /// [`xb_periodic_resyncs`](Self::xb_periodic_resyncs) is the option's firing counter: armed,
    /// their sum is the number of periods the unconditional cadence would have resynced on.
    /// Diagnostics only.
    // **Adaptive periodic cadence — periodic firing opportunities passed over**
    // (`Options::resync_period_adaptive`). `0` under the carry by construction, so the pair with
    // [`xb_periodic_resyncs`](Self::xb_periodic_resyncs) is the lever's firing observable: armed,
    // their sum is the number of periods the unconditional cadence would have resynced on.
    // Diagnostics only.
    pub xb_periodic_skips: u64,
    /// **basis repairs** — how many mid-solve singular refactorizes were *repaired* by
    /// rank-completion with logicals instead of aborting with `IterationLimit`. Each repair
    /// substitutes the logical `−eᵣ` for every dependent basic column (the deterministic set from
    /// [`Basis::dependent_pivots`](crate::lp::basis::Basis::dependent_pivots)) and confirms with an exact
    /// refactorize. Non-zero only on a path-dependent singular basis (e.g. `25fv47` dual+cap8); a
    /// gate asserts it fires there. Diagnostics only.
    pub singular_repairs: u64,
    /// **Other (uncategorized) refactorizes** — from-scratch rebuilds that pass through the single
    /// `refactorize_basis` choke point under **none** of the named *triggers* (startup /
    /// [residual][Self::residual_refactorizes] / [eta-budget][Self::eta_budget_refactorizes]). These
    /// are the *robustness* rebuilds: the dual-loop **cycle-break** refactorize, the no-entering /
    /// no-leaving **drift-retry** reinverts, the post-handoff **primal-cleanup** pre-factor, the
    /// primal no-progress retry, and the bound-flip→cost-shift fallback reset. This is the fourth
    /// **trigger** category, completing the choke-point trigger partition
    /// [`refactorizes`][Self::refactorizes] `== 1 (startup) + residual + eta_budget + other`, so the
    /// accounting identity holds regardless of which path fired (the identity previously
    /// assumed the named drift/eta triggers were exhaustive, which a `greenbea` budget-50 cycle-break
    /// falsified). Note [`singular_repairs`][Self::singular_repairs] is *not* a trigger and is **not**
    /// in this sum — a repair is an overlay on whichever trigger fired (including `other`), so
    /// counting it here would double-count a refactorize that both triggered and repaired (it does on
    /// `greenbea` at eta budget 100000). Diagnostics only.
    pub other_refactorizes: u64,
    /// **class-routed entering-column FTRAN** — how many entering-column solves took the
    /// hyper-sparse reachability path under
    /// [`Options::ftran_col_routing`](crate::lp::simplex::Options::ftran_col_routing). A guard-only
    /// counter: `0` whenever the routing is off (always dense), so a test can assert `on > 0 && off
    /// == 0`. Diagnostics only.
    // **class-routed entering-column FTRAN** — how many entering-column solves took the
    // hyper-sparse reachability path under
    // [`Options::ftran_col_routing`](crate::lp::simplex::Options::ftran_col_routing). A guard-only
    // observable: `0` whenever the routing is off (the always-dense carry), so the routing gate's
    // non-vacuity arm can assert `on > 0 && off == 0`. Diagnostics only.
    pub col_ftran_sparse_routes: u64,
    /// How many times the entering-column class's density estimator was fed from a **dense-routed**
    /// solve, under [`Options::density_sampling`](crate::lp::simplex::Options::density_sampling)'s
    /// two schemes: the default time-strided scheme feeds it `dense_routed / K_COL_OBS_STRIDE`
    /// times, the sampled scheme `dense_routed` times, on the same scan budget. Diagnostics only.
    // How many times the entering-column class's density estimator was fed from a **dense-routed**
    // solve, under
    // [`Options::density_sampling`](crate::lp::simplex::Options::density_sampling)'s two schemes. The
    // non-vacuity observable for the observation scheme: the time-strided carry feeds it
    // `dense_routed / K_COL_OBS_STRIDE` times, the sampled scheme `dense_routed` times, on the
    // same scan budget. Diagnostics only.
    pub col_obs_feeds: u64,
    /// **consumption-aware adjacency guard** — how many FT commits the relaxed live-nnz guard
    /// patched where the `× 3`-on-arena guard would have declined, under the paired
    /// [`Options::column_driven_update`](crate::lp::simplex::Options::column_driven_update) +
    /// [`Options::column_driven_consumption_guard`](crate::lp::simplex::Options::column_driven_consumption_guard)
    /// config. A guard-only counter: `0` whenever the pair is off, so a test can assert `on > 0 &&
    /// off == 0` — proving the relaxed guard genuinely rescued wide bumps. Diagnostics only.
    // **consumption-aware adjacency guard** — how many FT commits the relaxed live-nnz guard
    // patched where the shipped `× 3`-on-arena guard would have declined, under the paired
    // [`Options::column_driven_update`](crate::lp::simplex::Options::column_driven_update) +
    // [`Options::column_driven_consumption_guard`](crate::lp::simplex::Options::column_driven_consumption_guard) config. A
    // guard-only observable: `0` whenever the paired lever is off (the shipped guard), so the gate's
    // non-vacuity arm can assert `on > 0 && off == 0` — proving the relaxed guard genuinely rescued
    // wide bumps, not just that two identical carries agreed. Diagnostics only.
    pub adj_guard_relaxed_patches: u64,
    /// **append FT update scheme** — how many per-pivot basis updates ran the sequence-end
    /// delete/append kernel under
    /// [`Options::ft_scheme_append`](crate::lp::simplex::Options::ft_scheme_append). A guard-only
    /// counter: `0` whenever the scheme is off, so a test can assert `on > 0 && off == 0` — proving
    /// the Options→basis routing genuinely engaged. Diagnostics only.
    // **append the FT update scheme** — how many per-pivot basis updates ran the sequence-end
    // delete/append kernel under
    // [`Options::ft_scheme_append`](crate::lp::simplex::Options::ft_scheme_append). A guard-only
    // observable: `0` whenever the scheme is off (the carry's bump retriangularization), so the
    // scheme gate's non-vacuity arm can assert `on > 0 && off == 0` — proving the Options→basis
    // routing genuinely engaged, not just that two identical carries agreed. Diagnostics only.
    pub append_updates: u64,
    /// **packed FT update scheme** — how many per-pivot basis updates ran the packed-store
    /// kernel under [`Options::ft_scheme_packed`](crate::lp::simplex::Options::ft_scheme_packed).
    /// The shipped default since ADR 0074 (the packed FT-update scheme is the shipped default),
    /// so this reads `> 0` on a normal solve and `0` only under `lp.simplex.factorization.update.scheme = "carry"` or `append`;
    /// the packed gate's non-vacuity arm asserts that polarity. Diagnostics only.
    pub packed_updates: u64,
    /// **anchored column store** — how many per-pivot FT commits ran under the anchored
    /// discipline (base-row labels, unordered lists, swap-with-last delete). Since the ADR 0036 (the maintained column store is labelled by anchor, not by U-position) flip
    /// the store is the **default**, so this reads `> 0` on a normal solve and `0` only under
    /// `lp.simplex.factorization.update.column_driven.anchor = false`; the gate's non-vacuity arm asserts that polarity. Diagnostics only.
    pub anchor_updates: u64,
    /// **shifted-row append off elim's walk** — how many FT updates read the elimination's list of
    /// shifted-row spike nonzeros instead of re-gathering the bump window. A guard-only counter:
    /// `0` whenever the option is off, so a test can assert `on > 0 && off == 0`. Diagnostics only.
    // **shifted-row append off elim's walk** — how many FT updates read the elimination's
    // list of shifted-row spike nonzeros instead of re-gathering the bump window. A guard-only
    // observable: `0` whenever the lever is off (the window gather carry), so the gate's
    // non-vacuity arm can assert `on > 0 && off == 0`. Diagnostics only.
    pub shift_elim_updates: u64,
    /// How many shifted-row spike nonzeros were appended off the elimination's list. The
    /// coverage half of the pair: `shift_elim_updates > 0` proves the branch ran, this proves the
    /// bump windows actually carried entries. Diagnostics only.
    pub shift_elim_entries: u64,
    /// **index-driven dual CHUZR** — how many leaving-row choices ran on the maintained candidate
    /// set under [`Options::slipstream_candidate_set`](crate::lp::simplex::Options::slipstream_candidate_set). A guard-only
    /// counter: `0` whenever the option is off (the full sweep), so a test can assert `on > 0 &&
    /// off == 0`. Diagnostics only.
    // **index-driven dual CHUZR** — how many leaving-row choices ran on the maintained
    // candidate set under [`Options::slipstream_candidate_set`](crate::lp::simplex::Options::slipstream_candidate_set). A
    // guard-only observable: `0` whenever the lever is off (the full-sweep carry), so the gate's
    // non-vacuity arm can assert `on > 0 && off == 0`. Diagnostics only.
    pub chuzr_set_scans: u64,
    /// **maintained dual CHUZR sweep** — how many leaving-row choices ran on the maintained
    /// full-scan sweep under
    /// [`ChuzrSweep::Maintained`](crate::lp::simplex::ChuzrSweep::Maintained). A guard-only
    /// counter: `0` whenever it is off (the gather sweep, or a solve the candidate set took), so a
    /// test can assert `on > 0 && off == 0`. Diagnostics only.
    // **maintained dual CHUZR sweep** — how many leaving-row choices ran on the maintained
    // full-scan sweep under [`ChuzrSweep::Maintained`](crate::lp::simplex::ChuzrSweep::Maintained).
    // A guard-only observable: `0` whenever the arm is off (the gather carry, or a solve the
    // candidate set took), so the gate's non-vacuity arm can assert `on > 0 && off == 0`.
    // Diagnostics only.
    pub chuzr_maintained_scans: u64,
    /// **the merit-cutoff CHUZR list** ([`Options::row_choice_cutoff_list`](crate::lp::simplex::Options::row_choice_cutoff_list)):
    /// how many leaving-row choices the list arm made, how many times it rebuilt the list from
    /// all rows, and how many of those rebuilds set a positive cutoff (the mechanism proper —
    /// the exact-infeasible-set fallback below the sparse threshold is not it). Guard-only
    /// observables, `0` off the arm. Diagnostics only.
    pub chuzr_list_scans: u64,
    pub chuzr_list_rebuilds: u64,
    /// Lean list (`Options::row_choice_lean_list`): epoch changes served by a refresh under the
    /// current cutoff instead of a re-selection — the seam's firing observable (`0` off).
    pub chuzr_list_refreshes: u64,
    pub chuzr_list_cutoff_rebuilds: u64,
    /// **maintained dual CHUZR sweep — hoisted taboo rescans.** How many of those scans found
    /// their winning row masked (taboo or cycle-taboo) and fell back to the per-row-checked scan.
    /// `0` off the arm; the gate's taboo case asserts it moved. Diagnostics only.
    pub chuzr_taboo_rescans: u64,
    /// Total DSE CHUZR re-chooses (write-back-on-select rejections), each one extra
    /// leaving-row BTRAN. Perf's per-pivot storm metric (≈83/iter on degen3 under DSE); 0 off DSE.
    pub dse_rechooses: u64,
    /// **DSE weight-rot guard** — how many exact whole-vector weight recomputes fired (each is `m`
    /// BTRANs), under the smart trigger ([`crate::lp::simplex::DseConfig::smart_refresh`]) or the
    /// fixed-interval probe. Pairs with [`dse_rechooses`](Self::dse_rechooses): the guard trades a few
    /// `m`-BTRAN recomputes for collapsing the per-pivot re-choose storm. `0` when the guard is off.
    /// Diagnostics only.
    pub dse_recomputes: u64,
    /// **batched-recompute firing counter** — of the [`dse_recomputes`](Self::dse_recomputes)
    /// above, how many ran through the blocked B⁻ᵀ row-norms kernel
    /// (`lp.simplex.method.dual.pricing.steepest.recompute`) rather than the `m`-BTRAN
    /// per-row path. `0` on the per-row path, `> 0` only when the batched path fired (the event
    /// counter `dse_recomputes` bumps for either kernel, so it can't tell them apart). Diagnostics
    /// only.
    // **batched-recompute firing counter** — of the [`dse_recomputes`](Self::dse_recomputes)
    // above, how many ran through the blocked B⁻ᵀ row-norms kernel (`lp.simplex.method.dual.pricing.steepest.recompute`) rather
    // than the `m`-BTRAN per-row carry. `0` under the carry, `> 0` only when the batched path fired:
    // the discriminating non-vacuity observable for the same-optimum gate + Sprint ABBA (the event
    // counter `dse_recomputes` bumps for either kernel, so it can't tell them apart). Diagnostics only.
    pub dse_batched_recomputes: u64,
    /// **sustain — sweeps across rebuilds.** How many refactorized pivots ran the full
    /// Forrest–Goldfarb sweep where the unsustained schedule skips it. `0` with sustain off (and
    /// below the sustain m-bar); ≈ the DSE-phase rebuild count when
    /// `lp.simplex.method.dual.pricing.steepest.sustain` is armed. Diagnostics only.
    // **sustain — sweeps across rebuilds (non-vacuity for sustain change *a*).** How many
    // refactorized pivots ran the full Forrest–Goldfarb sweep where the carry's schedule skips it.
    // `0` under the carry (and below the sustain m-bar); ≈ the DSE-phase rebuild count when
    // `lp.simplex.method.dual.pricing.steepest.sustain` is armed. Diagnostics only.
    pub dse_refactor_sweeps: u64,
    /// **Exact-on-accept — accepted leaving rows whose stored DSE weight was replaced by the exact
    /// `ρᵀρ` before the recurrence consumed it** (`DseConfig::exact_on_accept`). A guard-only
    /// counter: `0` with the option off (which writes back only on a reject), one per accepted DSE
    /// CHUZR when it is on. Diagnostics only.
    // **Exact-on-accept — accepted leaving rows whose stored DSE weight was replaced by the exact
    // `ρᵀρ` before the recurrence consumed it** (`DseConfig::exact_on_accept`, the same write HiGHS makes in its own row-choice step).
    // A guard-only observable: `0` under the carry (which writes back only on a reject),
    // one per accepted DSE CHUZR when the lever is armed — the same-optimum gate's non-vacuity arm.
    // Diagnostics only.
    pub dse_exact_writes: u64,
    /// **`Options::price_accumulate` — projections served by the row-wise accumulate paths.**
    /// Guard-only: `0` with the option off, one per pivot-row projection it formed. Diagnostics
    /// only.
    // **`Options::price_accumulate` — projections served by the row-wise accumulate arms.**
    // Guard-only: `0` under the carry, one per pivot-row projection the lever formed. The
    // same-optimum gate's non-vacuity observable. Diagnostics only.
    pub price_accumulate_projections: u64,
    /// **Bound-flip perturbation — how many nonbasic costs the perturbation touched at the
    /// bound-flip phase-1→2 handoff** (`DualConfig::perturb_on_boundflip_phase1`,
    /// ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)). `0` when the
    /// option is off, when the solve never reached the handoff, or when the near-optimal gate
    /// (fewer than 1000 primal infeasibilities, all below 1e-3) skipped it. Diagnostics only.
    // **Bound-flip perturbation — how many nonbasic costs the perturbation touched at the
    // bound-flip phase-1→2 handoff** (`DualConfig::perturb_on_boundflip_phase1`, ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)). `0` when the
    // lever is off, when the solve never reached the handoff, or when the near-optimal gate
    // (fewer than 1000 primal infeasibilities, all below 1e-3) skipped it. The lever's firing
    // observable — the same-optimum gate's non-vacuity arm. Diagnostics only.
    pub perturb_bound_flip_applied: u64,
    /// **Perturb-before-phase-1 — how many costs the perturbation touched at the bound-flip phase-1
    /// entry** (`DualConfig::perturb_before_phase1`, the published timing). `0` when the option is
    /// off, when the solve never ran the bound-flip phase 1, or when the near-optimal gate skipped
    /// it. Diagnostics only.
    // **Perturb-before-phase-1 — how many costs the perturbation touched at the bound-flip
    // phase-1 entry** (`DualConfig::perturb_before_phase1`, the published timing). `0` when the
    // lever is off, when the solve never ran the bound-flip phase 1, or when the near-optimal gate
    // skipped it. The lever's firing observable — the same-optimum gate's non-vacuity arm.
    // Diagnostics only.
    pub perturb_before_phase1_applied: u64,
    /// **Warm re-solve entries whose cost perturbation was APPLIED at entry** — one per
    /// re-optimize call that perturbed, on either arm. `0` on a cold solve, which never reaches
    /// this entry point. Diagnostics only.
    pub perturb_warm_entry_applied: u64,
    /// **Warm re-solve entries whose cost perturbation the near-optimal gate DECLINED** — the
    /// default behaviour, and exactly the set of entries `DualConfig::perturb_warm_at_entry` would
    /// perturb instead. `0` with that option on by construction, and `0` on a cold solve. The pair
    /// with [`perturb_warm_entry_applied`](Self::perturb_warm_entry_applied) is what says whether
    /// the two settings can differ at all on a given workload: no declines, no difference.
    /// Diagnostics only.
    // **Warm re-solve entries whose cost perturbation the near-optimal gate DECLINED** — the
    // carry's behaviour, and exactly the set of entries `DualConfig::perturb_warm_at_entry`
    // would perturb instead. `0` under that arm by construction, and `0` on a cold solve.
    // The pair with [`perturb_warm_entry_applied`](Self::perturb_warm_entry_applied) is what says
    // whether the two arms can differ at all on a given workload: no declines, no difference.
    // Diagnostics only.
    pub perturb_warm_entry_declined: u64,
    /// **Published perturbation scope — basic variables whose cost the perturbation touched**
    /// (`DualConfig::perturb_scope == PerturbScope::All`). `0` under the default scope by
    /// construction, and `> 0` on every solve the published scope perturbs at all. Diagnostics
    /// only.
    // **Published perturbation scope — basic variables whose cost the perturbation touched**
    // (`DualConfig::perturb_scope == PerturbScope::All`). `0` under the carry scope by
    // construction, and `> 0` on every solve the published scope perturbs at all. The scope's
    // firing observable — the same-optimum gate's non-vacuity arm. Diagnostics only.
    pub perturb_basic_applied: u64,
    /// **Nonbasic costs the default-scope perturbation moved** (`DualConfig::perturb_scope ==
    /// PerturbScope::Nonbasic`), summed over every application in the solve. `0` means the
    /// near-optimal gate declined every application — the observable that tells a solve that ran
    /// unperturbed from one whose perturbation simply did not help. Diagnostics only.
    // **Nonbasic costs the carry-scope perturbation moved** (`DualConfig::perturb_scope ==
    // PerturbScope::Nonbasic`), summed over every application in the solve. `0` means the
    // near-optimal gate declined every application — the observable that tells a solve that ran
    // unperturbed from one whose perturbation simply did not help. Diagnostics only.
    pub perturb_nonbasic_applied: u64,
    /// **Crossing-cap firing observable** (`DualRatioConfig::crossing_cap`): candidates the dual
    /// ratio test budgeted below a full tolerance because they had already crossed their sign.
    /// `0` by construction with the cap off; the same-optimum gate's non-vacuity arm.
    pub crossing_cap_clamps: u64,
    /// **The pre-heap absorption stop's firing counter**
    /// (`lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort`): BFRT calls whose first group's
    /// absorption was decided before the heap (predicted in every build; skipped in release). `0`
    /// with the option off.
    // **The pre-heap absorption stop's firing observable** (`lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort`): BFRT calls
    // whose first group's absorption was decided before the heap (predicted in every build;
    // skipped in release). `0` under the carry.
    pub bfrt_g1_absorb_skips: u64,
    /// `lp.simplex.method.dual.ratio_test.crossing_cap`: the BFRT collects whose tie was wide enough for the cap to run its
    /// budgeted pass (`CROSSING_CAP_TIE_WIDTH` or more breakpoints in the tie band). `0` off.
    pub crossing_cap_wide_ties: u64,
    /// `lp.simplex.method.dual.ratio_test.absorb.crossings`: sign crossings shifted back to zero at the pass. `0` off.
    pub absorbed_crossings: u64,
    /// **The sparse candidate collection's firing counter**
    /// (`lp.simplex.method.dual.ratio_test.absorb.collect_sparse`): absorption passes that walked
    /// the update's collected candidates instead of the touched support. `0` with the option off.
    // **The sparse candidate collection's firing observable** (`lp.simplex.method.dual.ratio_test.absorb.collect_sparse`):
    // absorption passes that walked the update's collected candidates instead of the touched
    // support. `0` under the carry.
    pub absorb_sparse_candidate_walks: u64,
    /// **The standing-candidate walk's firing counter**
    /// (`lp.simplex.method.dual.ratio_test.absorb.collect_sparse`): absorption passes on a zero
    /// dual step that walked the standing candidates instead of the support. `0` with the option
    /// off.
    // **The standing-candidate walk's firing observable** (`lp.simplex.method.dual.ratio_test.absorb.collect_sparse`):
    // absorption passes on a zero dual step that walked the standing candidates instead of the
    // support. `0` under the carry.
    pub absorb_standing_walks: u64,
    /// The pivot at which a from-scratch recompute read the flip storm (it flipped more boxed
    /// columns than the pivots since the previous recompute); `None` when no recompute did.
    /// Read on every dual solve — under `lp.simplex.method.dual.ratio_test.absorb.gate = "storm"` it is the pivot the
    /// absorption armed at, under `always` and the off switch a diagnostic of whether the storm
    /// signature fired.
    pub absorb_armed_at: Option<u64>,
    /// `lp.simplex.method.dual.ratio_test.absorb.once`: crossings left standing for the recompute because their column had
    /// already been absorbed in this recompute interval. `0` off.
    pub absorb_once_deferred: u64,
    /// `lp.simplex.method.dual.ratio_test.absorb.bounded`: crossings left standing for the recompute because their column's
    /// accumulated absorbed shift had reached the optimality tolerance. `0` off.
    pub absorb_bounded_deferred: u64,
    /// The pricer a warm child on the persistent handle ran (`Options::reopt_edge_weight`);
    /// `None` on every other solve. What every dive says it chose.
    pub reopt_pricer: Option<crate::lp::simplex::EdgeWeightMode>,
    /// The form a warm child on the persistent handle was re-solved in
    /// (`Options::reopt_dual_form`); `None` on every other solve. `Some(Dual)` is the small-basis
    /// child's firing observable; a node the dual form could not carry reads `Some(Primal)` on a
    /// handle whose option asked for the dual form.
    pub reopt_form: Option<ReoptForm>,
    /// **Pair flips the primal driver's long-step ratio test took** (`Options::primal_long_step`):
    /// basic members of a `±` column pair driven to zero that handed their row to their partner
    /// instead of leaving, the mirror of the bound-flipping dual ratio test's flips. `0` off.
    pub primal_pair_flips: u64,
    /// **Rows the primal driver's right-hand-side perturbation touched** at phase-2 entry
    /// (`Options::primal_rhs_perturb_base`; stripped at optimality). `0` off or declined.
    pub primal_rhs_perturbed: u64,
    /// **The route's race** (`ReoptDualForm::Auto`): `Some(k)` on the dive's first child when both
    /// forms solved it — `k` the pivots the *other* arm spent (the shipped child's when the dual
    /// form won and is this solution; the dual form's, or 0 when it never seated, when the
    /// shipped child won). `None` on every other solve.
    pub reopt_race: Option<u64>,
    /// **The route's race, in work** ([`work`](Self::work)): `Some(w)` beside
    /// [`reopt_race`](Self::reopt_race) — `w` the work the *other* arm spent. The race gives
    /// both arms the same work each round, so this and this solution's own `work` differ by at
    /// most a round. `None` on every other solve.
    pub reopt_race_work: Option<u64>,
    /// **The warm child's pivot-budget abort** (`Options::reopt_pivot_budget`): `Some(k)` when
    /// this child first ran on Devex, spent its budget of `k` pivots (the root's own count)
    /// without concluding, and was re-entered on the same node from the parent's basis on exact
    /// steepest-edge weights — the solve reported here is the re-entry, `k` the pivots discarded
    /// before it. `None` on every other solve.
    pub reopt_budget_abort: Option<u64>,
    /// **The warm child's root restart** (`Options::reopt_root_restart`): `Some(k)` when this
    /// child spent its budget of `k` pivots (the root's own count) on its parent's basis without
    /// concluding, the root's basis started closer to feasible, and the node was re-solved from
    /// it — the solve reported here is the restart, `k` the pivots discarded before it. `None` on
    /// every other solve, a child that went on from where it paused included.
    pub reopt_root_restart: Option<u64>,
    /// **The warm child's τ-cost abort** (`Options::reopt_tau_guard`): `Some(k)` when this child
    /// first ran on the parent's inherited steepest-edge weights, measured its `τ = B⁻¹ρ` solve
    /// unaffordable over its first pivots, and was re-entered on the same node from the parent's
    /// basis on a fresh Devex framework — the solve reported here is the re-entry, `k` the pivots
    /// discarded before it. `None` on every other solve.
    pub reopt_tau_abort: Option<u64>,
    /// **dual-infeasibility repairs in the dual loop.** `dual_entering_cost_shifts`: pivots
    /// whose entering variable was wrong-signed and took a zero dual step with a cost shift (the
    /// same handling HiGHS applies to its own dual update); `dual_recompute_flips` / `dual_recompute_shifts`: boxed nonbasics flipped and
    /// one-sided/free nonbasics shifted by the from-scratch recompute's dual-infeasibility correction
    /// pass. All zero on a solve whose maintained duals never drifted wrong-signed. Diagnostics only.
    pub dual_entering_cost_shifts: u64,
    pub dual_recompute_flips: u64,
    pub dual_recompute_shifts: u64,
    /// **Perturbation applied by the recompute-time correction.** The near-optimal gate declined
    /// the cost perturbation at phase-2 entry, and a later from-scratch recompute found
    /// wrong-signed nonbasics — the mark of a dual-degenerate grind the entry census could not
    /// see — so the correction applied the perturbation then, instead of flipping the wrong-signed
    /// boxed nonbasics en masse. Zero on every solve that was perturbed at entry or never drifted;
    /// the mechanism's firing observable.
    pub dual_recompute_perturbations: u64,
    /// **Relative small-pivot rejections in the dual ratio test**
    /// ([`DualRatioConfig::small_pivot_rel`](crate::lp::simplex::DualRatioConfig::small_pivot_rel)):
    /// ratio tests whose chosen pivot sat below `rel · max|α_p·|` of its own row and were
    /// re-selected with every such candidate excluded. The mechanism's firing observable: zero
    /// on a solve whose chosen pivots are all genuine row entries, and zero under
    /// `lp.simplex.method.dual.ratio_test.small_pivot_rel = "off"`. Non-zero is the unbounded-ray regime of an infeasible LP
    /// (`vol1`), where the floor turns a singular-repair loop into the no-entering signal the
    /// Farkas-verified declaration consumes. Diagnostics only.
    pub dual_small_pivot_rejects: u64,
    /// **Dual pivots refused as below their entering column's resolution**: ratio tests whose
    /// chosen pivot element was at most `2⁸` machine epsilons of the largest entry of its
    /// entering column, a number with no correct digit, and were re-selected without it. Zero
    /// on a solve whose bases stay well conditioned. Non-zero where a pivot a few steps earlier
    /// left the basis nearly singular; refusing the next one lets the row report no entering
    /// column, which the Farkas-verified declaration consumes. Diagnostics only.
    pub dual_unresolved_pivot_rejects: u64,
    /// **The small-pivot floor's last-resort relaxation fired** — the dual reached its give-up
    /// branch (fresh data, primal-infeasible, every infeasible row tabooed), spent its one
    /// relaxation, and continued with every pivot admissible. `false` on every solve that
    /// concludes normally, so a `true` here is the whole signal that the floor was standing
    /// between the solve and its answer.
    pub dual_small_pivot_relaxed: bool,
    /// Hyper-sparse solves the **cancel** sent to the dense sweep — its firing counter (`0`
    /// whenever the cancel is disarmed, which is the default).
    // Hyper-sparse solves the **cancel** sent to the dense sweep — the lever's firing
    // observable (`0` whenever the cancel is disarmed, which is the carry).
    pub hyper_cancels: u64,
    /// Second triangles the per-triangle routing sent dense (`SparseLu::set_hyper_triangle`) — its
    /// firing counter (`0` disarmed, which is the default).
    // Second triangles the per-triangle routing sent dense (`SparseLu::set_hyper_triangle`) —
    // the lever's firing observable (`0` disarmed, which is the carry).
    pub hyper_triangle_dense_legs: u64,
    /// Solve legs the packed sparse kernels ordered by the mark-walk emit
    /// (`SparseLu::set_solve_mark_walk`) — the seam's firing observable (`0` disarmed).
    pub solve_mark_walk_emits: u64,
    /// Inversions the bump kernel's single-pass build ran (`SparseLu::set_invert_single_pass`)
    /// — the seam's firing observable (`0` disarmed).
    pub invert_single_pass_inverts: u64,
    /// **The lean dense FTRAN's firing counter** (`lp.simplex.solves.dense_lean`): dense FTRANs the
    /// lean path ran. `0` with it off.
    // **The lean dense FTRAN's firing observable** (`lp.simplex.solves.dense_lean`): dense FTRANs the lean
    // path ran. `0` under the carry.
    pub dense_solve_lean_solves: u64,
    /// Dense FTRANs the lean path seeded from a sparse right-hand side — the entering column's
    /// nonzeros or a sparse BTRAN result scattered into the work vector instead of gathered
    /// through the row permutation over all `m` rows. The non-vacuity observable of that seed.
    pub dense_solve_seeded_solves: u64,
    /// **dual-side strip on the cost-shift phase-1 path** (`Options::costshift_strip`).
    /// `dual_strip_rounds`: strip → repair → re-solve rounds taken after the shifted dual optimum;
    /// `dual_strip_flips` / `dual_strip_reshifts`: boxed nonbasics flipped to their other bound and
    /// one-sided/free nonbasics re-shifted by the rounds. Guard-only counters: all zero under the
    /// default bound-flip phase 1 (phase-1 costs are never shifted there), under
    /// `lp.simplex.method.dual.phase1.costshift.strip = false`, and on a cost-shift solve whose
    /// strip exposed nothing. Diagnostics only.
    // **dual-side strip on the cost-shift phase-1 path** (`Options::costshift_strip`).
    // `dual_strip_rounds`: strip → repair → re-solve rounds taken after the shifted dual optimum;
    // `dual_strip_flips` / `dual_strip_reshifts`: boxed nonbasics flipped to their other bound and
    // one-sided/free nonbasics re-shifted by the rounds. Guard-only observables: all zero under
    // the bound-flip carry (phase-1 costs are never shifted there), under
    // `lp.simplex.method.dual.phase1.costshift.strip = false`, and on a cost-shift solve whose strip exposed nothing — the
    // same-optimum gate's non-vacuity arm. Diagnostics only.
    pub dual_strip_rounds: u64,
    pub dual_strip_flips: u64,
    pub dual_strip_reshifts: u64,
    /// **Pivots of the exact final cleanup** on the cost-shift path: after the primal cleanup,
    /// wrong-signed reduced costs below the tolerance on columns with a finite range still added up
    /// to more than a relative 1e-9 of the objective, so the cleanup ran once more pricing at a
    /// millionth of the tolerance. Zero when the pass did not run. Diagnostics only.
    pub exact_cleanup_pivots: u64,
    /// **Dual pivot choices dropped after a repair**: the alpha cross-check rebuilt the
    /// factorization, the rebuild was singular and repaired, and the loop chose its leaving row
    /// and entering column again on the repaired basis instead of pivoting on the old choice.
    /// Zero on a solve whose cross-check never repairs. Diagnostics only.
    pub dual_choices_dropped_after_repair: u64,
    /// **Phase 1's stale reduced costs** (`Options::costshift_strip_recompute`).
    /// `dual_phase1_stale_entries`: phase-1 rounds and handoff phase 2s that started pricing on
    /// reduced costs computed before a strip changed the costs (`0` with the option on).
    /// `dual_phase1_strip_recomputes`: the strips the option answered by marking the reduced costs
    /// stale (`0` with it off). Diagnostics only.
    // **Phase 1's stale reduced costs** (`Options::costshift_strip_recompute`).
    // `dual_phase1_stale_entries`: phase-1 rounds and handoff phase 2s that started pricing on
    // reduced costs computed before a strip changed the costs (the carry's defect; `0` with the
    // lever on). `dual_phase1_strip_recomputes`: the strips the lever answered by marking the
    // reduced costs stale (`0` with it off). The same-optimum gate's mechanism and non-vacuity
    // arms read both. Diagnostics only.
    pub dual_phase1_stale_entries: u64,
    pub dual_phase1_strip_recomputes: u64,
    /// **dual Devex — weight updates taken.** How many pivots ran the reference-framework
    /// recurrence, i.e. how many pivots the Devex pricer actually priced. A guard-only counter: `0`
    /// under every other edge-weight mode, so a test can assert `devex > 0` with Devex and `== 0`
    /// without, and cannot pass on a pricer that never fired. Diagnostics only.
    // **dual Devex — weight updates taken.** How many pivots ran the reference-framework
    // recurrence, i.e. how many pivots the Devex pricer actually priced. A guard-only observable:
    // `0` under every other edge-weight mode, so a same-optimum gate's non-vacuity arm can assert
    // `devex > 0 && carry == 0` and cannot pass on a pricer that never fired. Diagnostics only.
    pub devex_iters: u64,
    /// **dual Devex — framework restarts.** How many times the maintained weights drifted past
    /// the accuracy bound (or the framework aged out) and the whole framework was rebuilt: reference
    /// set back to the current basics, weights back to `1`. Read against
    /// [`devex_iters`](Self::devex_iters) for the churn rate — this is Devex's entire accuracy story,
    /// since it has no repair path. `0` under every other edge-weight mode. Diagnostics only.
    pub devex_resets: u64,
    /// **DSE abandonment — did the switch fire?** `true` when the affordability criterion was
    /// sustained long enough that the solve gave up on steepest-edge and priced the rest of its
    /// pivots with the Devex reference framework. A guard-only observable: `false` whenever
    /// `lp.simplex.method.dual.pricing.steepest.fallback = "devex"` is off, so a gate's non-vacuity arm can assert `on && !off` and cannot pass on
    /// a switch that never engaged. Diagnostics only.
    pub dse_abandoned: bool,
    /// The iteration at which [`dse_abandoned`](Self::dse_abandoned) latched, `0` if it
    /// never did. Says *when* the configuration changed — a solve that switched on its second pivot
    /// and one that switched at 90% are the same boolean and completely different measurements.
    /// Diagnostics only.
    pub dse_abandon_iter: u64,
    /// **dual positive-edge — override counter.** How many committed dual pivots the positive-edge
    /// compatibility filter actually **overrode** the base (DSE) leaving choice — preferred a
    /// *compatible* (non-degenerate-step) row over the plain `Δ²/wᵢ` max. `0` unless
    /// [`crate::lp::simplex::PositiveEdgeConfig::enabled`] is armed with an effective band factor
    /// `psi < 1`; a test asserts this is `> 0` on a degenerate instance so it cannot pass with the
    /// filter a silent no-op. Diagnostics only — it never changes the optimum, only which
    /// equally-valid leaving row CHUZR picks.
    // **dual positive-edge — override (non-vacuity) counter.** How many committed dual pivots the
    // positive-edge compatibility filter actually **overrode** the base (DSE) leaving choice — preferred
    // a *compatible* (non-degenerate-step) row over the plain `Δ²/wᵢ` max. `0` unless
    // [`crate::lp::simplex::PositiveEdgeConfig::enabled`] is armed with an effective band factor `psi < 1`
    // (the lever firing); the same-optimum gate's **non-vacuity arm** asserts this is `> 0` on a
    // degenerate instance so the oracle gate cannot pass by the filter being a silent no-op. Diagnostics
    // only — it never changes the optimum, only which equally-valid leaving row CHUZR picks.
    pub positive_edge_overrides: u64,
    /// **dual Bland — arming (non-vacuity) counter.** Accepted dual CHUZR leaving-row picks
    /// chosen by the **Bland anti-cycling rule** (lowest-index; armed once `iters` passes the
    /// [`DebugSeams::dual_bland_iters`](crate::lp::simplex::DebugSeams::dual_bland_iters) /
    /// `ntot·8 + 200` trigger). `> 0` proves the Bland regime actually drove pivots: the
    /// pure-Bland pin (`dual_25fv47_bland_no_panic_no_oob`) reads it so an `Optimal` cannot pass as
    /// "Bland converged" when the forcing seam silently stopped forcing (the vacuity class
    /// where the guarded condition stops existing). Maintained unconditionally so a plain
    /// `--release` gate build reads it. Diagnostics only — it never changes the pick.
    pub dual_bland_picks: u64,
    /// **The [`dual_bland_picks`](Self::dual_bland_picks) complement.** Accepted dual CHUZR
    /// picks chosen by the ordinary rule (Dantzig/DSE/Devex) while Bland was NOT active. Under a
    /// forced trigger `T` the ordinary rule can fire only in the pre-arm window, so a pin asserts
    /// `dual_ordinary_picks ≤ T` per arming epoch — a fallback's iteration reset re-opens the
    /// window, and this counter is what turns that silent disarm into a visible number.
    pub dual_ordinary_picks: u64,
    /// **per-role density (measure-first)** — total DSE leaving-row **validation BTRANs**
    /// (`btran_leaving_row` in the CHUZR write-back loop), the unit-`e_p` storm role. With the two
    /// fields below it sizes how much of the DSE hyper-sparse-solve wall each solve role accounts for: the shared
    /// `btran_density` EWMA (fed by the denser pivot-row BTRAN) can force these dense even when their
    /// own result is sparse. `0` off DSE. Diagnostics only.
    ///
    /// Gated behind `#[cfg(feature = "stats")]`: the recording site runs a `len`/density scan per
    /// CHUZR purely for measurement, so a default release build compiles it out entirely.
    // Gated behind `#[cfg(feature = "stats")]`: the recording site runs a `len`/density scan
    // per CHUZR purely to size the lever, so a default release build compiles it out entirely.
    #[cfg(feature = "stats")]
    pub validation_btran_count: u64,
    /// **BFRT prefix probe (feature `stats`).** Total breakpoints the BFRT sorted vs the
    /// prefix the walk consumed — `1 − consumed/total` is the heap-form's removable sort tail.
    #[cfg(feature = "stats")]
    pub bfrt_bp_total: u64,
    #[cfg(feature = "stats")]
    pub bfrt_bp_consumed: u64,
    #[cfg(feature = "stats")]
    pub bfrt_calls: u64,
    /// **fixed-nonbasic census (feature `stats`).** Collected breakpoints whose variable is
    /// fixed (`lo == hi`), so it imposes no dual sign condition and bounds the step against a wall
    /// that is not there. `bfrt_bp_fixed / bfrt_bp_total` is the **share** — the list-length cost.
    #[cfg(feature = "stats")]
    pub bfrt_bp_fixed: u64,
    /// Nonbasics passing the `|α| > feas` guard: the pivot row's usable nonbasic support,
    /// the denominator that is not `m`.
    /// Of the fixed breakpoints, how many are logicals (equality-row slacks); the rest are
    /// fixed structural columns — a second population the equality-row census does not see.
    #[cfg(feature = "stats")]
    pub bfrt_bp_fixed_logical: u64,
    /// Of the minimum-ratio wins by a fixed variable, how many were logicals.
    #[cfg(feature = "stats")]
    pub bfrt_fixed_won_logical: u64,
    #[cfg(feature = "stats")]
    pub bfrt_scanned_total: u64,
    /// Of those, how many were fixed — the population in the row, before sign-eligibility.
    #[cfg(feature = "stats")]
    pub bfrt_scanned_fixed: u64,
    /// BFRT calls whose minimum-ratio pick was a fixed variable — the **win rate**, i.e.
    /// whether the spurious wall actually shortened the step rather than merely lengthening a list.
    #[cfg(feature = "stats")]
    pub bfrt_fixed_won: u64,
    /// **walk-skip probe (feature `stats`).** BFRT walk stop-cause split: first-group stop
    /// with a non-boxed member (order-independent — the skippable class) / first-group stop by
    /// absorption (needs the sorted sum) / walked past group 1 or exhausted.
    #[cfg(feature = "stats")]
    pub bfrt_g1_nonboxed: u64,
    #[cfg(feature = "stats")]
    pub bfrt_g1_absorb: u64,
    #[cfg(feature = "stats")]
    pub bfrt_multi_group: u64,
    /// Running sum of the validation BTRAN result support, so the **mean result density** is
    /// `validation_btran_support_sum / (validation_btran_count · m)`. Diagnostics only.
    #[cfg(feature = "stats")]
    pub validation_btran_support_sum: u64,
    /// How many validation BTRANs had a result density below the BTRAN hyper-sparse gate
    /// (`K_HYPER_BTRAN = 0.15`) — **sparse-routable**: their `ρ` is sparse enough to take the
    /// reachability path. The fraction `validation_btran_sparse_routable / validation_btran_count`
    /// says whether a per-role estimator split would pay: high ⇒ worth it; near zero ⇒ ρ is
    /// genuinely dense and the split would do nothing. Diagnostics only.
    // How many validation BTRANs had a result density below the BTRAN hyper-sparse gate
    // (`K_HYPER_BTRAN = 0.15`) — **sparse-routable**: their `ρ` is sparse enough to take the
    // reachability path. The fraction `validation_btran_sparse_routable / validation_btran_count` is
    // the lever-sizing number for the per-role estimator split: high ⇒ worth the math-gated
    // pivot-order risk; near-zero ⇒ the hard-tier ρ is genuinely dense and the split is a no-op there.
    // Diagnostics only.
    #[cfg(feature = "stats")]
    pub validation_btran_sparse_routable: u64,
    /// How many validation BTRANs the router actually sent down the **sparse** path.
    /// [`validation_btran_sparse_routable`](Self::validation_btran_sparse_routable) counts the ones
    /// that could have; this counts the ones that did, and `sparse_routable − routed_sparse` is the
    /// **misroute** — the only one of the three that sizes what a re-routing would gain.
    /// Diagnostics only.
    // How many validation BTRANs the router actually sent down the **sparse** path.
    // [`validation_btran_sparse_routable`](Self::validation_btran_sparse_routable) counts the ones
    // that could have; this counts the ones that did, and
    // `sparse_routable − routed_sparse` is the **misroute** — the only one of the three that sizes
    // a re-routing lever. Diagnostics only.
    #[cfg(feature = "stats")]
    pub validation_btran_routed_sparse: u64,
    /// **DSE-affordability sensor** — final EWMA of the τ-FTRAN's own result density (the
    /// same density HiGHS tracks for its own DSE row solve), the numerator of its own affordability ratio. Cannot be read off the shared
    /// `ftran_density`, which blends τ with the BFRT flip-fold solve. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_tau_density: f64,
    /// Final EWMA of the pivotal-row BTRAN density (the same density HiGHS tracks for its own row) — a denominator
    /// term: work the iteration performs anyway. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_ep_density: f64,
    /// Final EWMA of the entering-column FTRAN density (the same density HiGHS tracks for its own column) — the other
    /// denominator term. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_aq_density: f64,
    /// Final EWMA of the PRICE row's density (the same density HiGHS tracks for its own
    /// pivot row) — the third denominator term. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_ap_density: f64,
    /// Iterations whose affordability ratio cleared HiGHS's own bar (`> 1000` with τ density
    /// `> 0.01`). HiGHS switches DSE→Devex once this exceeds 5% of the iterations, after at least
    /// `0.1·(n+m)` of them — so `dse_cost_costly_iters / dse_cost_eval_iters` is the "would the field
    /// winner have abandoned DSE here?" ratio. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_costly_iters: u64,
    /// Iterations on which the measure could be evaluated (all denominator terms seeded) —
    /// the denominator of that ratio. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_eval_iters: u64,
    /// The largest DSE-affordability measure observed. Reported because a zero
    /// `dse_cost_costly_iters` cannot distinguish "nowhere near the bar" from "just under it", and the
    /// two imply very different things about porting the switch. Diagnostics only.
    #[cfg(feature = "stats")]
    pub dse_cost_measure_max: f64,
    /// **CHUZR scan-share probe** — how many O(m) leaving-row sweeps (`dual_choose_leaving`) ran
    /// across the solve. Total row-visits are `chuzr_sweep_calls · m`; `chuzr_sweep_calls / iters`
    /// is the re-choose storm amplification (to decide whether an incremental infeasibility list
    /// would cut a measurable scan). Diagnostics only; gated behind `#[cfg(feature = "stats")]` so
    /// a default release build compiles the recording out.
    // **CHUZR scan-share probe** — how many O(m) leaving-row sweeps (`dual_choose_leaving`) ran
    // across the solve. Total row-visits are `chuzr_sweep_calls · m`; `chuzr_sweep_calls / iters` is the
    // re-choose storm amplification (the scaffold to decide whether HiGHS's incremental infeasibility
    // list would cut a measurable hard-tier scan — gap). Diagnostics only; gated behind
    // `#[cfg(feature = "stats")]` so a default release build compiles the recording out.
    #[cfg(feature = "stats")]
    pub chuzr_sweep_calls: u64,
    /// **CHUZR scan-share probe — time attribution.** Total nanoseconds spent in the
    /// `dual_choose_leaving` O(m) sweep across the solve. Divided by the solve time it is the
    /// *share of the solve* the leaving-row scan consumes. Diagnostics only; gated behind
    /// `#[cfg(feature = "stats")]`.
    // **CHUZR scan-share probe — wall attribution.** Total nanoseconds spent in the
    // `dual_choose_leaving` O(m) sweep across the solve. Divided by the solve wall it is the *fraction of
    // wall* the leaving-row scan consumes — the decisive number (is the scan a material hard-tier
    // share post-?). Diagnostics only; gated behind `#[cfg(feature = "stats")]`.
    #[cfg(feature = "stats")]
    pub chuzr_sweep_nanos: u64,
    /// **visited-basis taboo** — how many times the dual loop detected a *live cycle* (a basis
    /// revisited on consecutive iterations) and broke it by tabooing the leaving row + forcing a
    /// refactorize. The deterministic anti-cycling backstop perturbation and EXPAND lack:
    /// non-zero only on a degenerate dual solve that would otherwise storm to the iteration cap (e.g.
    /// `degen3`/`greenbea` under DSE); a gate asserts it stays `0` on a non-degenerate solve and fires
    /// there. Diagnostics only — it never changes the optimum, only whether the loop escapes the cycle.
    pub dual_cycle_breaks: u64,
    /// How many times the primal phase 2's visited-basis detector tripped: a basis change that
    /// would revisit a basis on the iteration right after another revisit, whose entering variable
    /// is then masked from pricing until the next pivot. Zero on a solve that does not cycle.
    pub primal_cycle_breaks: u64,
    /// How many times the primal phase 1 or phase 2 widened the basic variables' bounds after as
    /// many pivots in a row as the basis has rows that left its objective where it was: a stall at
    /// a degenerate vertex. Zero on a solve that does not stall.
    pub primal_stall_perturbations: u64,
    /// **degeneracy characterization** — committed dual phase-2 pivots that made **no dual
    /// objective progress because the entering column's reduced cost was already zero** (`|d̄_q| ≤
    /// feasibility_tol`). A pivot's progress is `|d̄_q| · t`, so this counts the dual-degenerate
    /// half: the ties and flat objective stretches that make industrial LPs grind. Its share of
    /// [`iters`](Self::iters) characterizes how degenerate a model is. Measurement only;
    /// `#[cfg(feature = "stats")]`, so it is absent from a default release build.
    // **degeneracy characterization** — committed dual phase-2 pivots that made **no dual
    // objective progress because the entering column's reduced cost was already zero** (`|d̄_q| ≤
    // feasibility_tol`). A pivot's progress is `|d̄_q| · t`, so this counts the dual-degenerate half:
    // the ties and flat objective stretches that make industrial LPs grind. Its share of
    // [`iters`](Self::iters) is the observable characterizes forge draws against real
    // instances with. Measurement only; `#[cfg(feature = "stats")]`, so it is absent from a default
    // release build.
    #[cfg(feature = "stats")]
    pub degenerate_dual_pivots: u64,
    /// Committed dual phase-2 pivots whose **primal step length was zero** (`t ≤
    /// feasibility_tol`) — the entering variable enters the basis without moving. The
    /// primal-degeneracy half of the pair; see [`degenerate_dual_pivots`](Self::degenerate_dual_pivots).
    /// Measurement only; compiles out.
    #[cfg(feature = "stats")]
    pub zero_primal_step_pivots: u64,
    /// **Recompute-time repairs by magnitude** (feature `stats`): wrong-signed reduced costs found
    /// at a recompute, bucketed by |d̄| — `(tol, 1e-6]`, `(1e-6, 1e-5]`, `(1e-5, 1e-4]`,
    /// `> 1e-4` — and the largest. Diagnostics only; compiles out of a default release build.
    #[cfg(feature = "stats")]
    pub recompute_wrongsign_buckets: [u64; 4],
    #[cfg(feature = "stats")]
    pub recompute_wrongsign_max: f64,
    /// Measurement (feature `stats`): the first from-scratch recompute's boxed flips and the
    /// pivots since the solve began — the storm signature's first read.
    #[cfg(feature = "stats")]
    pub first_recompute_flips: u64,
    #[cfg(feature = "stats")]
    pub first_recompute_iters: u64,
    /// **BFRT** — total bound flips taken across the solve (boxed nonbasics moved to their opposite
    /// bound during the long-step ratio test). `0` when [`crate::lp::simplex::DualRatioConfig::bound_flip`] is
    /// off or on a 0 %-boxed instance (`degen3`/`25fv47`). With [`bound_flip_steps`](Self::bound_flip_steps)
    /// it gives the flips-per-long-step mechanism signal for the boxed-LP iteration win. Diagnostics only.
    pub bound_flips: u64,
    /// **BFRT** — how many dual pivots took at least one bound flip (a *long* step). The fraction
    /// `bound_flip_steps / iters` is the share of pivots BFRT lengthened. Diagnostics only.
    pub bound_flip_steps: u64,
    /// **Bound-flip → cost-shift fallback** — whether the dual [`DualPhase1Mode::BoundFlip`] phase
    /// 1 abandoned (a singular synthetic stall, or a degenerate post-handoff grind past the
    /// [`Phase1Strategy`] window) and re-solved via the robust cost-shifting phase 1. `false` on
    /// healthy models where bound-flip converges; `true` on degenerate roots such as assignment/QAP
    /// relaxations. Already-maintained dispatch state surfaced for introspection — never read on
    /// the solve path.
    ///
    /// [`DualPhase1Mode::BoundFlip`]: crate::lp::simplex::DualPhase1Mode::BoundFlip
    /// [`Phase1Strategy`]: crate::lp::simplex::Phase1Strategy
    // **Bound-flip → cost-shift fallback** — whether the dual [`DualPhase1Mode::BoundFlip`]
    // phase 1 abandoned (a singular synthetic stall, or a degenerate post-handoff grind past the
    // [`Phase1Strategy`] window) and re-solved via the robust cost-shifting phase 1. `false` on the
    // entire broad-9 where bound-flip converges; `true` only on the degenerate assignment/QAP roots.
    // Already-maintained dispatch state surfaced for introspection — never read on the solve path.
    pub bound_flip_phase1_fell_back: bool,
    /// **phase-1 handoff observable** — the bound-flip **post-handoff** dual-loop iteration count:
    /// how many true-bounds dual pivots ran before the loop converged or tripped the early-abandon
    /// window. When it *abandoned*
    /// ([`bound_flip_phase1_fell_back`](Self::bound_flip_phase1_fell_back) is `true`) this reads
    /// the [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy) abandon window (`Adaptive` 5000 /
    /// `ntot` vs `Conservative` 20000); when it converged it reads the convergence count. `0` when
    /// bound-flip never reached the post-handoff loop (synthetic-only conclusion, the primal
    /// driver, a warm dual root). Diagnostics only.
    // **phase-1 handoff observable** — the bound-flip **post-handoff** dual-loop iteration count:
    // how many true-bounds dual pivots ran before the loop converged or tripped the early-abandon
    // window. When it *abandoned* ([`bound_flip_phase1_fell_back`](Self::bound_flip_phase1_fell_back) is
    // `true`) this reads the [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy) abandon window
    // (`Adaptive` 5000 / `ntot` vs `Conservative` 20000) — the non-vacuity observable proving the lever
    // cut the wasted bound-flip pass; when it converged it reads the convergence count. `0` when
    // bound-flip never reached the post-handoff loop (synthetic-only conclusion, the primal driver, a
    // warm dual root). Diagnostics / gate observable only.
    pub bound_flip_handoff_iters: u64,
    /// **pace-check non-vacuity observable** — the post-handoff pivot count at which the pace
    /// check (`Options::phase1_pace_check`) tripped the abandon cap early, `0` when it never
    /// tripped (option off, loop converged, or the pace stayed above the projection bar). On a trip,
    /// [`bound_flip_phase1_fell_back`](Self::bound_flip_phase1_fell_back) is `true` and
    /// [`bound_flip_handoff_iters`](Self::bound_flip_handoff_iters) reads this same (tripped) count
    /// rather than the full abandon window.
    pub pace_check_trip_iter: u64,
    /// **Cold-start dual-infeasibility census** — wrong-signed nonbasic structurals at the
    /// all-logical start (`d̄_j = c_j`) that a bound flip fixes for free (a finite opposite bound).
    /// Diagnostics; the route input for `Options::phase1_auto_shift_share`.
    pub phase1_coldstart_flippable: u64,
    /// The rest of that census — one-sided / free wrong-signed columns that only a cost shift or
    /// an artificial bound can make dual-feasible. Their share of the census is the route feature.
    pub phase1_coldstart_shiftable: u64,
    /// **`Options::phase1_auto_shift_share` firing observable** — did the route send this solve to
    /// the cost-shift phase 1 (`true`) instead of the default bound-flip phase 1. `false` by
    /// default.
    // **`Options::phase1_auto_shift_share` firing observable** — did the route send this solve to
    // the cost-shift phase 1 (`true`) instead of the bound-flip carry. `false` under the carry.
    pub phase1_routed_costshift: bool,
    /// **stall high-water mark.** The longest run of consecutive dual pivot attempts that committed
    /// nothing, over the whole solve. It is the measurement that set the stall budget's constant —
    /// the bar had to clear the *healthy* tail, since a legitimate degenerate stretch can reject
    /// many candidates between commits, and on healthy solves that tail is exactly **1**. `0` on a
    /// solve with no dual pivots.
    ///
    /// **Reading it when the budget fires: it lands on the cap PLUS ONE, not the cap.** The mark is
    /// solve-wide and the abandon does not reset it, so the cost-shift retry's first attempt bumps
    /// it once more before that attempt commits. At the shipped `PHASE1_STALL_CAP = 64` a grinding
    /// solve therefore reads **65**, which looks like an off-by-one and is not — it is two loops
    /// sharing one high-water mark. Pinned by `the_shipped_cap_fires_once_on_a_real_grinder`.
    // **stall high-water mark.** The longest run of consecutive dual pivot attempts that
    // committed nothing, over the whole solve. It is the measurement that set the stall budget's
    // constant — the bar had to clear the *healthy* tail, since a legitimate degenerate stretch
    // can reject many candidates between commits, and the census put that tail at exactly **1**
    // on every measured cell. `0` on a solve with no dual pivots.
    //
    // **Reading it when the budget fires: it lands on the cap PLUS ONE, not the cap.** The mark is
    // solve-wide and the abandon does not reset it, so the cost-shift retry's first attempt bumps
    // it once more before that attempt commits. At the shipped `PHASE1_STALL_CAP = 64` a grinding
    // cell therefore reads **65**, which looks like an off-by-one and is not — it is two loops
    // sharing one high-water mark. Pinned by `the_shipped_cap_fires_once_on_a_real_grinder`.
    pub max_stall_since_commit: u64,
    /// **ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause)** how
    /// many times the synthetic phase-1 stall budget fired: `> 0` on a grinding model, `== 0` on
    /// the same model under `lp.simplex.method.dual.phase1.stall_budget = false`. The budget is the
    /// **compiled default**, so a non-zero reading here is the shipped behaviour; `0` means either
    /// a healthy solve (the overwhelming majority — the healthy high-water stall is 1) or the
    /// budget switched off.
    // **ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause)** how many times the synthetic phase-1 stall budget fired. The two-sided
    // non-vacuity observable: `> 0` on a grinding cell, `== 0` on the same cell under
    // `lp.simplex.method.dual.phase1.stall_budget = false`. Since the promotion the budget is the **compiled default**, so a
    // non-zero reading here is the shipped behaviour rather than a lever arm; `0` means either a
    // healthy solve (the overwhelming majority — the healthy high-water stall is 1) or the
    // carry-escape.
    pub phase1_stall_abandons: u64,
    /// **abandoned-attempt observables.** When bound-flip phase 1 abandons, the cost-shift
    /// retry resets the iteration count and re-takes every phase snapshot, so the discarded
    /// attempt's cost is invisible to every other field here — which is how `mushroom-best`'s
    /// 1.13 s grind was once booked as form-build cost. These two are captured immediately before
    /// that reset: `phase1_abandoned_wall_secs` is the whole abandoned `dual_phase1_bound_flip`
    /// span, `phase1_abandoned_iters` its pivot count.
    ///
    /// Both `0` when phase 1 did not abandon — read them beside
    /// [`bound_flip_phase1_fell_back`](Self::bound_flip_phase1_fell_back), which is what separates
    /// "never abandoned" from "abandoned immediately".
    ///
    /// **Caveat — `phase1_abandoned_iters` can read `0` on a solve that abandons.** An attempt can
    /// burn real time while committing **no counted iterations**, with `bound_flip_handoff_iters`
    /// at `0` too, when the abandon comes from the synthetic-stall path rather than the
    /// post-handoff budget. The zero is the diagnostic, not a bug: it says the grind is not made of
    /// committed pivots, so a work-priced abandon budget cannot be triggered by counting them. Kept
    /// first-class anyway — a budget must be able to read the attempt's own count at run time
    /// rather than difference two other counters, and a solve whose abandon *is* pivot-driven would
    /// show it here.
    // **Measured caveat — `phase1_abandoned_iters` reads `0` on every cell that abandons so far.**
    // On `mushroom-best` and `fastxgemm-n2r6s0t2` the attempt burns 1.12 s and 0.08 s while
    // committing **no counted iterations**, and `bound_flip_handoff_iters` is `0` too, so the
    // abandon comes from the synthetic-stall path rather than the post-handoff budget.
    // The zero is the diagnostic, not a bug: it says the grind is not made of committed pivots, so
    // a work-priced abandon budget cannot be triggered by counting them. Kept first-class anyway —
    // a budget must be able to read the attempt's own count at run time rather than difference two
    // other counters, and a cell whose abandon *is* pivot-driven would show it here.
    pub phase1_abandoned_wall_secs: f64,
    pub phase1_abandoned_iters: u64,
    /// **Farkas / dual infeasibility certificate** — populated *only* when the dual driver
    /// concludes [`Status::Infeasible`], `None` otherwise (the optimal path stays zero-cost). The ray
    /// `y` proves the primal is infeasible: `yᵀA ≤ 0 < yᵀb` (Farkas' lemma). It is the
    /// row multiplier `y = ±B⁻ᵀ e_{p}` of the leaving row that had no eligible entering variable
    /// (dual unbounded ⇔ primal infeasible), formed by one BTRAN at the `Infeasible` exit — not
    /// per-iteration. Length `m`. Validate with [`farkas_ray_is_valid`](crate::lp::simplex::farkas_ray_is_valid).
    /// `Infeasible` is already a *proof* status (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)); this is the observable certificate
    /// (validation-gate Gate 3, and the seed for infeasibility-based conflict analysis later).
    pub farkas_ray: Option<Vec<f64>>,
    /// Per-phase iteration/wall/refactorize breakdown. Diagnostics only.
    pub phases: PhaseBreakdown,
    /// **Final dual steepest-edge reference weights** at termination (Gate-4 HOOK 2).
    /// Row-indexed, length `m`: `dse_weights[i] ≈ ‖B⁻ᵀeᵢ‖²` — the squared norm of row `i` of `B⁻¹`,
    /// the leaving-row steepest-edge weight the dual CHUZR prices against. `Some` **only** when the
    /// solve ran the dual driver with [`EdgeWeightMode::DualSteepestEdge`](crate::lp::simplex::EdgeWeightMode);
    /// `None` under Dantzig (the solver keeps no weights) and under the primal driver. These are the
    /// maintained recurrence's values *at termination* (post-CHUZR write-back). Diagnostics /
    /// test-introspection only — never read on the solve path.
    pub dse_weights: Option<Vec<f64>>,
    /// **The final basis** at termination (Gate-4 HOOK 2). Length `m`: `basic_vars[i]` is the
    /// index (into the `ntot = n + m` structural-then-logical variable space) of the variable basic
    /// in row `i`. Lets a test reconstruct `B` (and an oracle `B⁻¹`) to cross-check the maintained
    /// `dse_weights` against a dense `‖B⁻ᵀeᵢ‖²`. Diagnostics / test-introspection only.
    pub basic_vars: Vec<usize>,
    /// **The complete per-variable basis status** at termination (surface 3) — length
    /// `ntot = n + m` (structurals then logicals). Together with [`basic_vars`][Self::basic_vars]
    /// this is the full warm-start state: which variables are basic, and at which bound every
    /// nonbasic one sits (with boxed variables [`basic_vars`][Self::basic_vars] alone is not
    /// enough). Meaningful for a *concluded* solve (`Optimal` / `Infeasible` / `Unbounded`, where
    /// the true boxes are restored); on `IterationLimit` a phase-1 interrupt may leave statuses
    /// against the synthetic phase-1 bounds. Empty when no simplex ran (presolve-proven
    /// infeasible). **Reduced space under presolve** (like `basic_vars`): when presolve reduced the
    /// model, indices refer to the reduced LP's columns — a B&B reoptimization session binds below
    /// presolve precisely to avoid this mapping.
    pub var_status: Vec<BasisStatus>,
    /// **The components that produced this solution** — the seven per-pivot components the solve
    /// ran with (basis, primal pricing, primal ratio test, orchestrator, dual pricer, dual ratio test,
    /// dual phase 1), rendered `(a, b, …)` with each component's name.
    ///
    /// It is built from the components that **executed**, not from a table describing what should
    /// have executed, so it cannot drift from the truth. That is what makes it a guardrail rather than
    /// documentation: [`carry_composition`](crate::lp::simplex::carry_composition) names the *shipped*
    /// composition, and a test asserts the two agree under [`Options::default`](crate::lp::simplex::Options::default). Together
    /// with the `carry_identity_is_pinned` golden — which pins the default `Options` *values* —
    /// it closes the loop: that test catches a moved **Config value**, this one catches a moved
    /// **component identity**.
    ///
    /// Empty when no simplex ran (presolve proved infeasibility structurally). Built once per
    /// *solve*, never per pivot.
    pub composition: String,
    /// **primal start-construction (crash) counter.** How many structural columns the
    /// [`start_crash`](crate::lp::simplex::Options::start_crash) construction seated into the
    /// starting basis before the first solve. `0` on every solve that did not run the crash — the
    /// default dual, the no-crash primal, a presolve-proven conclusion. A test reads it to check
    /// the crash fired: `> 0` with the option on, `0` without. Set once at solve start, never
    /// per-pivot.
    // **primal start-construction (crash) non-vacuity counter.** How many structural columns
    // the [`start_crash`](crate::lp::simplex::Options::start_crash) construction seated into the starting
    // basis before the first solve. `0` on every solve that did not run the crash — the dual carry,
    // the no-crash primal, a presolve-proven conclusion. The correctness gate reads it as the crash's
    // guard-only observable: `> 0` proves the crash fired and seated a nonzero number of structural
    // columns with the lever on, `0` without. Set once at solve start, never per-pivot.
    pub crash_seated: usize,
    /// **crash-abandon observable.** `true` when a start-construction crash produced a
    /// singular basis and was **abandoned** to the all-logical start (a plain-primal fallback that
    /// pays none of the O(m³) repair — the safety fix for the seymour/uct-subprob wedges). `false`
    /// on every solve where the crash either was not run, ran successfully, or was not armed. The
    /// safety gate reads it to prove the abandon path fired on a wedge-shape instance. Set once at
    /// solve start, never per-pivot.
    pub crash_abandoned: bool,
    /// **The primal driver's hand-off to the dual.** `true` when primal phase 1 ended on an
    /// infeasible point whose phase-1 rays did not prove infeasibility, and the solve was finished
    /// by the dual driver from that basis, as the dual hands its cleanup to the primal. `false` on
    /// every other solve.
    pub phase1_dual_handoff: bool,
    /// **warm-restart abandon observable.** `true` when a warm re-solve ([`reoptimize`] or the
    /// persistent handle) restored a parent basis that factorized **singular** and abandoned it to
    /// the all-logical start — the cold dual from `B = −I` — instead of running the exact
    /// rank-completion repair. That repair is an O(m³) elimination bounded only by the solve's
    /// deadline: on a 20k-row node it consumed the entire time cap at zero iterations and then
    /// reported `singular_basis`. A donated basis that does not factor is a bad warm start, and a
    /// bad warm start's fallback is a cold solve, not a stall. `false` on every cold solve and on
    /// every warm re-solve whose parent basis factored. Set once at re-entry, never per-pivot.
    ///
    /// [`reoptimize`]: crate::lp::simplex::reoptimize
    pub warm_restart_abandoned: bool,
    /// **How the node-shape selector routed this solve** (`Off` unless
    /// [`method_by_shape`](crate::lp::simplex::Options::method_by_shape) was armed) — see
    /// [`NodeShapeRoute`]. Set once by the [`solve`] entry (or the CLI), never per-pivot; `Off` on
    /// every other entry point.
    ///
    /// [`solve`]: crate::lp::simplex::solve
    // **increment 2 — how the node-shape selector routed this solve** (`Off` unless
    // [`method_by_shape`](crate::lp::simplex::Options::method_by_shape) was armed). The
    // non-vacuity / carry-tax observable — see [`NodeShapeRoute`]. Set once by the [`solve`] entry
    // (or the CLI), never per-pivot; `Off` on every other entry point.
    pub node_shape_route: NodeShapeRoute,
    /// **Whether matrix scaling actually engaged on this solve.** `true` when the
    /// [`GeometricMean`](crate::lp::scaling::GeometricMean) gate fired and the model was solved
    /// scaled (and the primal unscaled on return); `false` when the scaler declined (identity) or
    /// no scaling entry point was used. Set once by [`solve_scaled`], never per-pivot.
    ///
    /// [`Options::scale`]: crate::lp::simplex::Options::scale
    /// [`solve_scaled`]: crate::lp::simplex::solve_scaled
    // **Whether matrix scaling actually engaged on this solve.** `true` when the
    // [`GeometricMean`](crate::lp::scaling::GeometricMean) gate fired and the model was solved
    // scaled (and the primal unscaled on return); `false` when the scaler declined (identity)
    // or no scaling entry point was used. The non-vacuity observable for [`Options::scale`]:
    // until the library `solve` ignored the flag and only the CLI scaled, and nothing on
    // the `Solution` could say so. Set once by [`solve_scaled`], never per-pivot.
    pub scaling_applied: bool,
    /// **Whether an unscaled solve's optimum was re-solved scaled.** An unscaled solve (scaling
    /// off, or the scaler declined) reads each row's dual at the absolute tolerance, and a row of
    /// large entries carries a dual too small to read there, so a vertex can read optimal without
    /// being optimal. `true` when the final basis failed that reading in the row-scaled space and
    /// the model was solved again with geometric-mean scaling; this solution is that second solve.
    pub rescaled_after_row_check: bool,
    /// The row duals `y` at the final basis — `Bᵀy = c_B` — in the objective sense and
    /// coordinates of **the model the simplex solved** (a maximization model negates;
    /// [`solve_scaled`] unscales; presolve does **not** lift them, so under presolve they are the
    /// reduced model's, one per reduced row). Empty on every outcome but
    /// [`Optimal`](Status::Optimal). The dualizer reads the dual form's row duals back as the
    /// primal solution ([`solve_dualized`]) inside presolve, where the coordinates agree.
    ///
    /// [`solve_scaled`]: crate::lp::simplex::solve_scaled
    /// [`solve_dualized`]: crate::lp::simplex::solve_dualized
    pub row_duals: Vec<f64>,
    /// `true` when the solve ran on the LP dual ([`solve_dualized`]) and `x`, `objective` and
    /// [`row_duals`](Self::row_duals) were mapped back to the model as given; every count on this
    /// solution is then the dual form's.
    ///
    /// [`solve_dualized`]: crate::lp::simplex::solve_dualized
    pub dualized: bool,
    /// **The routed DSE-recompute decision, when the route ran.** `None` unless the unit was armed
    /// ([`adaptive_dse_batch_enabled`](crate::lp::simplex::Options::adaptive_dse_batch_enabled), or
    /// an explicit [`adaptive_dse_batch`](crate::lp::simplex::Options::adaptive_dse_batch));
    /// `Some(batched)` records what [`crate::lp::adaptive::instance::dse_batch`] chose for this
    /// instance (`true` = the batched B⁻ᵀ kernel, `false` = the per-row BTRAN recompute). A test
    /// proves the predictor fired — and chose differently from the static default somewhere — by
    /// reading this, not by trusting the flag.
    // **The routed DSE-recompute decision, when the route ran.** `None` unless the
    // unit was armed
    // ([`adaptive_dse_batch_enabled`](crate::lp::simplex::Options::adaptive_dse_batch_enabled) — tuned
    // einheit, or an explicit [`adaptive_dse_batch`](crate::lp::simplex::Options::adaptive_dse_batch));
    // `Some(batched)` records what [`crate::lp::adaptive::instance::dse_batch`] chose for this instance
    // (`true` = the batched B⁻ᵀ kernel, `false` = the per-row BTRAN carry). The non-vacuity
    // observable: a gate proves the predictor fired — and chose differently from the static
    // default somewhere — by reading this, not by trusting the flag.
    pub adaptive_dse_batch: Option<bool>,
    /// **The routed refactorize-clock α, when the route ran.** `None` unless the
    /// unit was armed
    /// ([`adaptive_refactor_clock_enabled`](crate::lp::simplex::Options::adaptive_refactor_clock_enabled));
    /// `Some(route)` records what [`crate::lp::adaptive::instance::refactor_clock`] chose for this instance.
    ///
    /// Recording the route is a *firing canary*, not proof the knob changed work — two α values
    /// can produce the identical refactorize schedule. The gate's non-vacuity arm pairs this with
    /// [`refactorizes`](Self::refactorizes) differing from the static default's count, which is
    /// the same rule the training labels are screened on.
    pub adaptive_refactor_clock: Option<crate::lp::adaptive::instance::RefactorClockRoute>,
    /// **How the slipstream size route decided this solve.** `None` unless the route was armed
    /// ([`Options::slipstream_by_size`](crate::lp::simplex::Options::slipstream_by_size), i.e.
    /// `lp.simplex.method.dual.slipstream.mode = "by_size"`); `Some(true)` means the members engaged,
    /// `Some(false)` that the model sat below the break-even and the solve ran the defaults.
    ///
    /// The route's own non-vacuity observable — a gate proves the route fired, and decided *both*
    /// ways across a probe pool, by reading this. That the members then did work is a separate
    /// claim, carried by their own counters ([`xfold_sparse_folds`](Self::xfold_sparse_folds)).
    // **increment 6 — how the slipstream size route decided this solve.** `None` unless the
    // route was armed ([`Options::slipstream_by_size`](crate::lp::simplex::Options::slipstream_by_size),
    // i.e. `lp.simplex.method.dual.slipstream.mode = "by_size"`); `Some(true)` means the members engaged, `Some(false)` that the model
    // sat below the break-even and the solve ran the carry.
    pub slipstream_by_size: Option<bool>,
    /// **Which compound (dual pricer) the route chose for this solve.** `None` means the
    /// unit was **not armed** — the resolver
    /// ([`adaptive_compound_enabled`](crate::lp::simplex::Options::adaptive_compound_enabled)) said no,
    /// so no decision was taken; it is not a third class. `Some(route)` records what
    /// [`crate::lp::adaptive::instance::compound`] chose.
    ///
    /// **Recording a route is a firing canary only** — it proves the unit ran, never that the
    /// pricer changed, and the two come apart in exactly the case that matters:
    /// [`CompoundRoute::Hard`](crate::lp::adaptive::instance::CompoundRoute::Hard) *is* the shipped
    /// `edge_weight`, so a route that answers `Hard` everywhere (which the placeholder tree does by
    /// construction) reports a fired unit and a byte-identical default solve. A test must pair this
    /// with [`devex_iters`](Self::devex_iters) — nonzero on a `Soft` solve, zero on a `Hard` one
    /// (the only other way that counter moves is the default-off
    /// `lp.simplex.method.dual.pricing.steepest.fallback = "devex"` switch) — to claim the pricer actually
    /// moved.
    // **Recording a route is a firing canary only** — it proves the unit ran, never that the
    // pricer changed, and the two come apart in exactly the case that matters:
    // [`CompoundRoute::Hard`](crate::lp::adaptive::instance::CompoundRoute::Hard) *is* the shipped
    // `edge_weight`, so a route that answers `Hard` everywhere (which the placeholder tree
    // does by construction) reports a fired unit and a byte-identical carry solve. A gate must
    // pair this with [`devex_iters`](Self::devex_iters) — nonzero on a `Soft` solve, zero on a
    // `Hard` one (the only other way that counter moves is the default-off `lp.simplex.method.dual.pricing.steepest.fallback = "devex"` switch)
    // — to claim the pricer actually moved, the same non-vacuity rule the training labels are
    // screened on.
    pub adaptive_compound: Option<crate::lp::adaptive::instance::CompoundRoute>,
    /// **Which form the dualize route chose for this solve.** `None` means the unit was not armed;
    /// `Some(route)` is the decision the pipeline took from the presolved model's dimensions. Pair
    /// it with [`dualized`](Self::dualized): a `Dual` route sets it, a `Primal` route leaves the
    /// solve byte-identical to an unrouted one.
    // **Which form the dualize route chose for this solve.** `None` means the unit was not
    // armed; `Some(route)` is the decision the pipeline took from the presolved model's
    // dimensions. Pair it with [`dualized`](Self::dualized) for non-vacuity: a `Dual` route
    // sets it, a `Primal` route leaves the carry solve byte-identical.
    pub adaptive_dualize: Option<crate::lp::adaptive::instance::DualizeRoute>,
    /// **Which FT-chain pair the route chose for this solve.** `None` means the unit was **not
    /// armed** — the resolver
    /// ([`adaptive_ft_chain_enabled`](crate::lp::simplex::Options::adaptive_ft_chain_enabled)) said no,
    /// so no decision was taken; it is not a fourth class. `Some(route)` records what
    /// [`crate::lp::adaptive::instance::ft_chain`] chose. Recording a route proves the unit ran, not
    /// that any work changed: pair a `ClockOff` route with [`refactorizes`](Self::refactorizes)
    /// and an `Append` route with [`append_updates`](Self::append_updates) to claim the knob moved.
    pub adaptive_ft_chain: Option<crate::lp::adaptive::instance::FtChainRoute>,
    /// **What the interior-point method did**, when it solved this model
    /// ([`crate::lp::ipm::solve`]); `None` for a simplex solve.
    pub ipm: Option<crate::lp::ipm::IpmReport>,
}

impl Solution {
    /// Every simplex iteration the solve committed: [`iters`](Self::iters) plus the pivots of an
    /// abandoned bound-flip phase 1 ([`phase1_abandoned_iters`](Self::phase1_abandoned_iters)).
    /// An abandoned attempt can also spend time without committing a pivot, which neither count
    /// shows; its wall is [`phase1_abandoned_wall_secs`](Self::phase1_abandoned_wall_secs).
    #[must_use]
    pub fn iters_total(&self) -> u64 {
        self.iters + self.phase1_abandoned_iters
    }

    /// The outcome when **presolve proved infeasibility structurally** and no simplex ran.
    ///
    /// Exists to have exactly ONE definition of "no solve happened". It previously lived as a literal
    /// in `simplex::solve_with_presolve` **and** a second copy in the CLI, and the copies drifted: the
    /// CLI's never gained the `stats`-gated fields, so `--features einheit-lp/stats` (the LP engine's own crate then) **did not
    /// compile** — silently, because nothing builds that feature. Since `stats` is the designated gate
    /// for all new pure-measurement instrumentation, the rot blocked adding any. One constructor means
    /// a new field is a one-place change.
    #[must_use]
    pub fn structurally_infeasible() -> Self {
        Self {
            status: Status::Infeasible,
            stop_reason: StopReason::Concluded,
            stopped_by: None,
            objective: f64::NAN,
            x: Vec::new(),
            iters: 0,
            work: 0,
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
            col_ftran_sparse_routes: 0,
            col_obs_feeds: 0,
            adj_guard_relaxed_patches: 0,
            append_updates: 0,
            packed_updates: 0,
            anchor_updates: 0,
            shift_elim_updates: 0,
            shift_elim_entries: 0,
            chuzr_set_scans: 0,
            chuzr_maintained_scans: 0,
            chuzr_list_scans: 0,
            chuzr_list_rebuilds: 0,
            chuzr_list_refreshes: 0,
            chuzr_list_cutoff_rebuilds: 0,
            chuzr_taboo_rescans: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            dse_batched_recomputes: 0,
            dse_refactor_sweeps: 0,
            dse_exact_writes: 0,
            price_accumulate_projections: 0,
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
            primal_pair_flips: 0,
            primal_rhs_perturbed: 0,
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
            // Presolve-proven infeasible — no solve ran (HOOK 2).
            dse_weights: None,
            basic_vars: Vec::new(),
            var_status: Vec::new(),
            // Presolve proved infeasibility structurally — no simplex composition ran.
            composition: String::new(),
            // Presolve-proven infeasible — no crash construction ran.
            crash_seated: 0,
            crash_abandoned: false, // no crash ran
            phase1_dual_handoff: false,
            warm_restart_abandoned: false, // not a warm re-solve
            // Presolve-proven infeasible — the selector never ran (inc2).
            node_shape_route: NodeShapeRoute::Off,
            scaling_applied: false,
            rescaled_after_row_check: false,
            row_duals: Vec::new(),
            dualized: false,
            // Presolve-proven infeasible — no solve ran, so no prediction either.
            adaptive_dse_batch: None,
            adaptive_refactor_clock: None,
            slipstream_by_size: None,
            adaptive_compound: None,
            adaptive_dualize: None,
            adaptive_ft_chain: None,
            ipm: None,
        }
    }
}
