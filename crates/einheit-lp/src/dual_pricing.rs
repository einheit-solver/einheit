//! Dual pricing — the pluggable dual leaving-row (edge-weight) rule (ADR 0002 (Pluggable strategies), Phase 2).
//!
//! Where [`Pricing`](crate::pricing::Pricing) is the *primal* entering-variable rule, `DualPricer`
//! is its dual counterpart: which **basic** variable **leaves** is scored by an edge weight, and the
//! rule trades per-pivot weight-maintenance cost against iteration count. It is the shipped carry's
//! most important pricing decision — the dual driver is the default — so, like the primal rule, it is
//! a **statically-dispatched type**, not a runtime enum (ADR 0002 (Pluggable strategies),
//! ADR 0004 (Hot-path zero-overhead policy)).
//!
//! Three rules ship, matching the three [`EdgeWeightMode`](crate::simplex::EdgeWeightMode) the CLI
//! selects between:
//! - [`DualDantzig`] — score the raw bound violation `Δᵢ`. No per-row edge state; the baseline /
//!   oracle. Cheap per step, many steps.
//! - [`DualSteepestEdge`] — the dual steepest-edge rule: score `Δᵢ² / wᵢ` against the reference
//!   weights `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, maintained by the Forrest–Goldfarb rank-1 recurrence with the HiGHS
//!   write-back-on-select drift control. Far fewer iterations; the shipped carry. Its tuning is
//!   [`DseConfig`] (nested off the flag bag in Phase 1).
//! - [`DualDevex`] — the reference-framework rule: the same `Δᵢ² / wᵢ` scoring against weights
//!   that approximate the edge norm **restricted to a reference set of variables**, maintained from
//!   the pivotal row and entering column the iteration already computes. No `τ = B⁻¹ρ` FTRAN and no
//!   `m`-BTRAN recompute — the cheap middle between Dantzig's pivot count and DSE's per-pivot tax.
//!   Default-off; it exists as the destination a DSE-affordability switch can fall back to.
//!
//! ## Two independent discriminants, not one ladder
//!
//! [`USES_EDGE_WEIGHTS`](DualPricer::USES_EDGE_WEIGHTS) says the driver allocates the per-row weight
//! vector and CHUZR scores `Δᵢ²/wᵢ`; [`USES_STEEPEST_EDGE`](DualPricer::USES_STEEPEST_EDGE) says
//! those weights are *exact edge norms*, which is what licenses the DSE-specific machinery — the `τ`
//! FTRAN, the Forrest–Goldfarb sweep, the write-back-on-select validation against `ρᵀρ`, and the
//! exact whole-vector recompute. Devex sets the first and clears the second: it wants the scoring
//! but none of the exactness apparatus, because its weights are not norms of `B⁻ᵀeᵢ` at all.
//!
//! ## Phase 2 shape — identity as a type, state still on the driver
//!
//! This is the first step of the Phase 2
//! lift. Today the DSE-vs-Dantzig choice is a construction-time flag
//! (`opts.driver == Dual && opts.edge_weight == DualSteepestEdge`) that decides whether the row-weight
//! `Vec` is allocated; the dual hot loop then dispatches on `!dse_weight.is_empty()`. This trait makes
//! the *identity* a **compile-time type parameter** `DP: DualPricer` on the `Solver`, so that decision
//! monomorphizes on [`DualPricer::USES_STEEPEST_EDGE`] with no runtime branch, and the carry is a
//! nameable type (`DualSteepestEdge`) instead of an enum value.
//!
//! The DSE numeric **state** (`dse_weight`, `dse_tau`, the rank-1 sweep, the recompute, positive-edge)
//! now lives on [`DualSimplex`](crate::simplex) alongside this marker, since the Phase-4 carve;
//! its per-pivot **behaviour** still sits on sibling `impl Solver` blocks and reaches that state
//! through `self.dual`. Growing the behavioural seam (`choose_leaving` / `on_pivot` / the
//! `validate_weights` rot-guard) onto this trait needs those methods to take a borrowed
//! `SimplexCore<F, O>` instead of `&mut self`-over-everything, which in turn needs the shared
//! plumbing that still touches DSE state (`refactorize_basis`, `apply_step`) split into a core
//! operation plus a driver hook. Keeping the trait identity-only until then is what makes each step
//! byte-identical by construction — zero float operations move, only the dispatch predicate turns
//! compile-time.
//!
//! ## Semantics, not policy
//!
//! Like the primal rule, a dual pricer may pick *any* eligible leaving row — that only changes *which*
//! optimal vertex and how many iterations, never the optimum (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Anti-cycling (dual
//! Bland after enough degenerate steps) lives in the driver and overrides the rule when engaged, so
//! termination holds regardless of the pricer.

use crate::simplex::DseConfig;

/// The dual leaving-row (edge-weight) rule (ADR 0002 (Pluggable strategies) pluggable strategy). Selected as a **type**
/// parameter of the solver and dispatched statically on the per-pivot hot path.
///
/// Phase 2 exposes the rule's **identity** — its associated tuning [`Config`](Self::Config)
/// and the monomorphized [`USES_STEEPEST_EDGE`](Self::USES_STEEPEST_EDGE) discriminant the driver
/// gates on — the weight state it governs sits on `DualSimplex` beside it (Phase 4). The
/// behavioural methods (leaving-row selection, the post-pivot weight update, the weight-rot
/// recompute) move onto this trait once the driver methods take a borrowed `SimplexCore` rather than
/// `&mut self` over everything; see the module docs for what that is waiting on.
pub trait DualPricer {
    /// The rule's compile-time tuning, defaulting field-by-field to the carry's `const`s so an unset
    /// config is byte-identical to the shipped default ([`DseConfig`] for steepest-edge; `()` for
    /// Dantzig, which has none).
    type Config: Default + Clone;

    /// Whether this rule scores by a **per-row edge weight** (`Δᵢ²/wᵢ`) rather than the raw violation.
    /// The driver allocates the row-weight vector **iff** this is `true` (and the dual driver is
    /// running); `false` selects the raw-violation Dantzig path with no edge state. Both
    /// [`DualSteepestEdge`] and [`DualDevex`] set it — they differ in what the weights *mean* and how
    /// they are maintained, not in how CHUZR reads them, so the scoring loop is shared and carries no
    /// extra branch.
    const USES_EDGE_WEIGHTS: bool;

    /// Whether those weights are **exact steepest-edge norms** `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`. This is the gate on
    /// every piece of machinery that is only meaningful for a norm: the `τ = B⁻¹ρ` FTRAN, the
    /// Forrest–Goldfarb rank-1 sweep, the write-back-on-select validation against the exact `ρᵀρ`,
    /// and the exact whole-vector recompute. A monomorphized constant, so the hot loop carries no
    /// branch and a `false` arm compiles the machinery out entirely.
    const USES_STEEPEST_EDGE: bool;

    /// Whether this rule maintains **Devex reference-framework** weights — the per-pivot `max` update
    /// plus the framework reset. Mutually exclusive with [`USES_STEEPEST_EDGE`](Self::USES_STEEPEST_EDGE);
    /// both false is Dantzig.
    const USES_DEVEX: bool;
}

/// Dual Dantzig: enter the leaving row with the largest raw bound violation `Δᵢ`. No per-row edge
/// state, no extra FTRAN — the cheap baseline and the DSE oracle.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualDantzig;

impl DualPricer for DualDantzig {
    type Config = ();
    const USES_EDGE_WEIGHTS: bool = false;
    const USES_STEEPEST_EDGE: bool = false;
    const USES_DEVEX: bool = false;
}

/// Dual steepest-edge: score each infeasible basic row by `Δᵢ² / wᵢ`, where `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`
/// is the reference edge weight maintained by the Forrest–Goldfarb rank-1 recurrence and the HiGHS
/// write-back-on-select drift control. Far fewer iterations than Dantzig at the cost of one extra
/// FTRAN (`τ = B⁻¹ρ`) per pivot plus the cheap weight sweep. The shipped carry; tuned by
/// [`DseConfig`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DualSteepestEdge;

impl DualPricer for DualSteepestEdge {
    type Config = DseConfig;
    const USES_EDGE_WEIGHTS: bool = true;
    const USES_STEEPEST_EDGE: bool = true;
    const USES_DEVEX: bool = false;
}

/// Dual Devex: score each infeasible basic row by `Δᵢ² / wᵢ` exactly as steepest-edge does,
/// but against **reference-framework** weights rather than exact edge norms. The framework fixes a
/// reference set `R` (the basic variables at framework setup) and every weight starts at `1`; `wᵢ`
/// then tracks a lower bound on `‖(B⁻ᵀeᵢ)|_R‖²` through a per-pivot `max` over the entering column's
/// support. Both inputs — the pivotal row and the entering column image — are already computed by the
/// iteration, so Devex costs **no extra solve at all**: no `τ = B⁻¹ρ` FTRAN, no `m`-BTRAN recompute.
///
/// The weights are an approximation the recurrence cannot repair, so accuracy is restored by
/// *restarting*: when the maintained weight of a pivotal row diverges too far from its exact
/// reference-framework value the whole framework is rebuilt (weights back to `1`, reference set back
/// to the current basics). See the `devex` module for the recurrence, the reset bound, and their
/// provenance.
///
/// Default-off. Its role in the slipstream configuration is the *destination* — the rule a
/// DSE-affordability switch can fall back to on instances where the steepest-edge tax does not pay.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualDevex;

impl DualPricer for DualDevex {
    type Config = ();
    const USES_EDGE_WEIGHTS: bool = true;
    const USES_STEEPEST_EDGE: bool = false;
    const USES_DEVEX: bool = true;
}
