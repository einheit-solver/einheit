//! Dual phase-1 — the pluggable rule that reaches dual feasibility from a cold root (ADR 0002 (Pluggable strategies),
//! Phase 3).
//!
//! Before the dual phase-2 spine can run, the basis must be made **dual-feasible**. Two strategies
//! ship, matching the two the driver selects between today via
//! [`DualPhase1Mode`](crate::simplex::DualPhase1Mode) (the runtime selector, renamed from the old
//! `DualPhase1` enum so this trait can take the clean name — the same split as
//! [`EdgeWeightMode`](crate::simplex::EdgeWeightMode) vs [`DualPricer`](crate::dual_pricing::DualPricer)):
//! - [`CostShiftPhase1`] — the spine: shift the wrong-signed nonbasic costs to synthesize a
//!   dual-feasible problem, solve it, then strip the shift. Robust; the safe default until BoundFlip
//!   proves out. No config.
//! - [`BoundFlipPhase1`] — the structural start: flip nonbasics across a synthetic-bound
//!   subproblem to reach a dual-feasible handoff without a primal cleanup. The shipped carry; its
//!   abandon-window policy (Conservative/Adaptive — [`Phase1Strategy`])
//!   is its [`Config`](DualPhase1::Config).
//!
//! ## Phase 3 shape — a COLD seam (identity as a type, dispatch stays cold)
//!
//! Unlike the [`DualPricer`](crate::dual_pricing::DualPricer) and
//! [`DualRatioTest`](crate::dual_ratio_test::DualRatioTest) hot seams, dual phase-1 runs **once per
//! solve**, before the phase-2 hot loop. So per the plan
//! it is lifted to a type parameter for **identity/naming** only — the `run()` dispatch stays a
//! cold branch on [`USES_BOUND_FLIP`](DualPhase1::USES_BOUND_FLIP), never a hot-loop type parameter,
//! so it does not multiply the phase-2 loop's monomorphizations. Type-param-for-identity,
//! cold-dispatch-for-execution. The phase-1 methods (`dual_phase1`, `dual_phase1_bound_flip`) stay
//! on the driver, gated by the const → byte-identical, zero float operations move.
//!
//! ## Semantics, not policy
//!
//! Either strategy establishes the same dual-feasible starting frame (up to which feasible root it
//! lands on); the choice changes the phase-1 pivot path, never the optimum (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). On a
//! degenerate root BoundFlip may fall back to the cost-shift path — that fallback is internal to the
//! carry and unaffected by this seam.

use crate::simplex::Phase1Strategy;

/// The dual phase-1 rule (ADR 0002 (Pluggable strategies) pluggable strategy) — reach dual feasibility from a cold root.
/// Selected as a **type** parameter of the solver, but dispatched **cold** (once per solve), so it
/// is a naming/identity seam rather than a hot-loop monomorphization axis: making it hot would
/// stamp out a second copy of the ~5000-line phase-2 loop for a branch taken once per solve.
///
/// Phase 3 exposes the rule's **identity** — its associated [`Config`](Self::Config) and the
/// [`USES_BOUND_FLIP`](Self::USES_BOUND_FLIP) discriminant the `run()` dispatch gates on — the
/// phase-1 bookkeeping it governs sits on `DualSimplex` beside it (Phase 4). The
/// `reach_dual_feasible` behavioural method moves onto this trait once the driver methods take a
/// borrowed `SimplexCore` rather than `&mut self` over everything.
pub trait DualPhase1 {
    /// The rule's compile-time policy, defaulting to the carry's `const`s ([`Phase1Strategy`] — the
    /// abandon window — for BoundFlip; `()` for cost-shift, which has none).
    type Config: Default + Clone;

    /// Whether this rule is the **bound-flip** start (vs the cost-shift spine). The driver
    /// takes the bound-flip phase-1 path **iff** this is `true`. Replaces the runtime
    /// `opts.dual_phase1 == DualPhase1Mode::BoundFlip` branch with a monomorphized constant — but the
    /// branch stays **cold** (once per solve), so no hot-loop code multiplies.
    const USES_BOUND_FLIP: bool;
}

/// The cost-shifting dual phase-1 spine: synthesize a dual-feasible problem by shifting
/// wrong-signed nonbasic costs, solve, then strip. Robust; the safe default.
#[derive(Debug, Default, Clone, Copy)]
pub struct CostShiftPhase1;

impl DualPhase1 for CostShiftPhase1 {
    type Config = ();
    const USES_BOUND_FLIP: bool = false;
}

/// The bound-flipping dual phase-1: reach a dual-feasible handoff through a synthetic-bound
/// subproblem, no primal cleanup. The shipped carry; its abandon window is [`Phase1Strategy`].
#[derive(Debug, Default, Clone, Copy)]
pub struct BoundFlipPhase1;

impl DualPhase1 for BoundFlipPhase1 {
    type Config = Phase1Strategy;
    const USES_BOUND_FLIP: bool = true;
}
