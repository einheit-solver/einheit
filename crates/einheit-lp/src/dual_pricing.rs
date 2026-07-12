//! Dual pricing — the pluggable dual leaving-row (edge-weight) rule (ADR 0002, #819 Phase 2).
//!
//! Where [`Pricing`](crate::pricing::Pricing) is the *primal* entering-variable rule, `DualPricer`
//! is its dual counterpart: which **basic** variable **leaves** is scored by an edge weight, and the
//! rule trades per-pivot weight-maintenance cost against iteration count. It is the shipped carry's
//! most important pricing decision — the dual driver is the default — so, like the primal rule, it is
//! a **statically-dispatched type**, not a runtime enum ([[0002-pluggable-strategies]],
//! [[0004-hot-path-zero-overhead]]).
//!
//! Two rules ship, matching the two [`EdgeWeightMode`](crate::simplex::EdgeWeightMode) the CLI
//! selects between:
//! - [`DualDantzig`] — score the raw bound violation `Δᵢ`. No per-row edge state; the baseline /
//!   oracle. Cheap per step, many steps.
//! - [`DualSteepestEdge`] — the #139 dual steepest-edge rule: score `Δᵢ² / wᵢ` against the reference
//!   weights `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, maintained by the Forrest–Goldfarb rank-1 recurrence with the HiGHS
//!   write-back-on-select drift control. Far fewer iterations; the shipped carry. Its tuning is
//!   [`DseConfig`] (nested off the flag bag in Phase 1, #909).
//!
//! ## Phase 2 shape — identity as a type, state still on the driver
//!
//! This is the first step of the [[2026-07-01-solver-pluggability-architecture-audit|#819 Phase 2]]
//! lift. Today the DSE-vs-Dantzig choice is a construction-time flag
//! (`opts.driver == Dual && opts.edge_weight == DualSteepestEdge`) that decides whether the row-weight
//! `Vec` is allocated; the dual hot loop then dispatches on `!dse_weight.is_empty()`. This trait makes
//! the *identity* a **compile-time type parameter** `DP: DualPricer` on the `Solver`, so that decision
//! monomorphizes on [`DualPricer::USES_STEEPEST_EDGE`] with no runtime branch, and the carry is a
//! nameable type (`DualSteepestEdge`) instead of an enum value.
//!
//! The DSE numeric **state** (`dse_weight`, `dse_tau`, the rank-1 sweep, the recompute, positive-edge)
//! and its per-pivot behaviour stay on the driver for now — they are threaded through the shared
//! `btran_leaving_row`/factorization plumbing and the CHUZR sweep's taboo + positive-edge state, so
//! relocating them into the pricer wants the `SimplexCore<F, O>` view that arrives with the Phase 4
//! backend carve. The behavioural seam (`choose_leaving` / `on_pivot` / the #22 `validate_weights`
//! rot-guard) grows onto this trait then; keeping it identity-only here keeps Phase 2 byte-identical
//! by construction (zero float operations move — only the dispatch predicate turns compile-time).
//!
//! ## Semantics, not policy
//!
//! Like the primal rule, a dual pricer may pick *any* eligible leaving row — that only changes *which*
//! optimal vertex and how many iterations, never the optimum (REQ-CORRECT-05). Anti-cycling (dual
//! Bland after enough degenerate steps) lives in the driver and overrides the rule when engaged, so
//! termination holds regardless of the pricer.

use crate::simplex::DseConfig;

/// The dual leaving-row (edge-weight) rule (ADR 0002 pluggable strategy). Selected as a **type**
/// parameter of the solver and dispatched statically on the per-pivot hot path.
///
/// Phase 2 (#819) exposes the rule's **identity** — its associated tuning [`Config`](Self::Config)
/// and the monomorphized [`USES_STEEPEST_EDGE`](Self::USES_STEEPEST_EDGE) discriminant the driver
/// gates on. The behavioural methods (leaving-row selection, the post-pivot weight update, the #22
/// weight-rot recompute) move onto this trait in a later phase, once the shared factorization view is
/// carved so the pricer can own its weight state without fighting the borrow checker.
pub trait DualPricer {
    /// The rule's compile-time tuning, defaulting field-by-field to the carry's `const`s so an unset
    /// config is byte-identical to the shipped default ([`DseConfig`] for steepest-edge; `()` for
    /// Dantzig, which has none).
    type Config: Default + Clone;

    /// Whether this rule maintains dual steepest-edge reference weights. The driver allocates the
    /// row-weight state and takes the `Δᵢ²/wᵢ` scoring / weight-update / recompute paths **iff** this
    /// is `true` (and the dual driver is running); `false` selects the raw-violation Dantzig path with
    /// no edge state. This replaces the runtime `edge_weight == DualSteepestEdge` construction gate
    /// with a monomorphized constant, so the hot loop carries no branch.
    const USES_STEEPEST_EDGE: bool;
}

/// Dual Dantzig: enter the leaving row with the largest raw bound violation `Δᵢ`. No per-row edge
/// state, no extra FTRAN — the cheap baseline and the DSE oracle.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualDantzig;

impl DualPricer for DualDantzig {
    type Config = ();
    const USES_STEEPEST_EDGE: bool = false;
}

/// Dual steepest-edge (#139): score each infeasible basic row by `Δᵢ² / wᵢ`, where `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`
/// is the reference edge weight maintained by the Forrest–Goldfarb rank-1 recurrence and the HiGHS
/// write-back-on-select drift control. Far fewer iterations than Dantzig at the cost of one extra
/// FTRAN (`τ = B⁻¹ρ`) per pivot plus the cheap weight sweep. The shipped carry; tuned by
/// [`DseConfig`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DualSteepestEdge;

impl DualPricer for DualSteepestEdge {
    type Config = DseConfig;
    const USES_STEEPEST_EDGE: bool = true;
}
