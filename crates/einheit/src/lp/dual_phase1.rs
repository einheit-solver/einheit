//! Dual phase-1 — the pluggable rule that reaches dual feasibility from a cold root (ADR 0002 (Pluggable strategies),
//! Phase 3).
//!
//! Before the dual phase-2 spine can run, the basis must be made **dual-feasible**. Two strategies
//! ship, matching the two the driver selects between today via
//! [`DualPhase1Mode`](crate::lp::simplex::DualPhase1Mode) (the runtime selector, renamed from the old
//! `DualPhase1` enum so this trait can take the clean name — the same split as
//! [`EdgeWeightMode`](crate::lp::simplex::EdgeWeightMode) vs [`DualPricer`](crate::lp::dual_pricing::DualPricer)):
//! - [`CostShiftPhase1`] — the spine: shift the wrong-signed nonbasic costs to synthesize a
//!   dual-feasible problem, solve it, then strip the shift. Robust; the safe default until BoundFlip
//!   proves out. No config.
//! - [`BoundFlipPhase1`] — the structural start: flip nonbasics across a synthetic-bound subproblem
//!   to reach a dual-feasible handoff without a primal cleanup. The default; its abandon-window
//!   policy (Conservative/Adaptive — [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy)) is its
//!   tuning.
//!
//! ## A cold seat
//!
//! Unlike the [`DualPricer`](crate::lp::dual_pricing::DualPricer) and
//! [`DualRatioTest`](crate::lp::dual_ratio_test::DualRatioTest), dual phase 1 runs **once per solve**,
//! before the phase-2 loop. The `run()` dispatch reads
//! [`USES_BOUND_FLIP`](DualPhase1::USES_BOUND_FLIP) once; the phase-1 methods (`dual_phase1`,
//! `dual_phase1_bound_flip`) live on the driver.
//!
//! ## Semantics, not policy
//!
//! Either strategy establishes the same dual-feasible starting frame (up to which feasible root it
//! lands on); the choice changes the phase-1 pivot path, never the optimum (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). On a
//! degenerate root BoundFlip may fall back to the cost-shift path — that fallback is internal to the
//! carry and unaffected by this seam.
// - [`BoundFlipPhase1`] — the structural start: flip nonbasics across a synthetic-bound
//   subproblem to reach a dual-feasible handoff without a primal cleanup. The shipped carry; its
//   abandon-window policy (Conservative/Adaptive — [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy)) is its tuning.

/// The dual phase-1 rule (ADR 0002 (Pluggable strategies)) — reach dual feasibility from a cold
/// root. Its capability is read once per solve and dispatched once per solve.
pub trait DualPhase1 {
    /// Whether this rule is the **bound-flip** start (vs the cost-shift spine). The driver
    /// takes the bound-flip phase-1 path **iff** this is `true`.
    const USES_BOUND_FLIP: bool;
}

/// The cost-shifting dual phase-1 spine: synthesize a dual-feasible problem by shifting
/// wrong-signed nonbasic costs, solve, then strip. Robust; the safe default.
#[derive(Debug, Default, Clone, Copy)]
pub struct CostShiftPhase1;

impl DualPhase1 for CostShiftPhase1 {
    const USES_BOUND_FLIP: bool = false;
}

/// The bound-flipping dual phase-1: reach a dual-feasible handoff through a synthetic-bound
/// subproblem, no primal cleanup. The default; its abandon window is
/// [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy).
// The bound-flipping dual phase-1: reach a dual-feasible handoff through a synthetic-bound
// subproblem, no primal cleanup. The shipped carry; its abandon window is [`Phase1Strategy`](crate::lp::simplex::Phase1Strategy).
#[derive(Debug, Default, Clone, Copy)]
pub struct BoundFlipPhase1;

impl DualPhase1 for BoundFlipPhase1 {
    const USES_BOUND_FLIP: bool = true;
}
