//! Dual ratio test — the pluggable dual leaving-step (CHUZC) rule (ADR 0002, #819 Phase 3).
//!
//! Where [`RatioTest`](crate::ratio_test::RatioTest) is the *primal* leaving-variable rule,
//! `DualRatioTest` is its dual counterpart: given the pivotal row `α` and the reduced costs, which
//! nonbasic variable **enters** (and how far the dual step travels) is decided here. It is the dual
//! analogue of [`DualPricer`](crate::dual_pricing::DualPricer) — a statically-dispatched type, not a
//! runtime `bound_flip` bool ([[0002-pluggable-strategies]], [[0004-hot-path-zero-overhead]]).
//!
//! Two rules ship, matching the two the CHUZC call site selects between today via
//! [`DualRatioConfig::bound_flip`](crate::simplex::DualRatioConfig):
//! - [`DualTextbookRatio`] — the exact smallest-ratio test (with the #359 largeAlpha stabilization
//!   band). A single pivot per iteration; the #137 spine baseline and the BFRT oracle. No config.
//! - [`DualBfrtRatio`] — the #140/#582 **bound-flipping ratio test**: the dual *long step* that flips
//!   boxed nonbasics across their range in one iteration, plus the #359 pivot-growth guard. The
//!   shipped carry; its tuning ([`DualRatioConfig`] — `pivot_growth`,
//!   `dual_pivot_growth`, …) lives on this type.
//!
//! ## Phase 3 shape — identity as a type, logic still on the driver
//!
//! Mirrors the #819 Phase 2 `DualPricer` lift:
//! today the BFRT-vs-textbook choice is the per-CHUZC runtime branch `if opts.dual.ratio.bound_flip`
//! (`dual.rs`); this trait makes the *identity* a compile-time type parameter `DR: DualRatioTest` on
//! the `Solver`, dispatched on [`DualRatioTest::USES_BOUND_FLIP`] with no runtime branch, and names
//! the carry a type (`DualBfrtRatio`). The ratio-test **methods** (`dual_ratio_test`,
//! `dual_ratio_test_bfrt`, `apply_bound_flips`) stay on sibling `impl Solver` blocks, gated by the
//! type const — so zero float operations move and the change is byte-identical by construction. The
//! #1034 Phase-4 carve moved the *state* onto [`DualSimplex`](crate::simplex); the methods follow
//! once they take a borrowed `SimplexCore` instead of `&mut self` over everything. Under Bland the long step is disabled regardless, so
//! anti-cycling is unaffected by the choice.
//!
//! ## Semantics, not policy
//!
//! Both rules pick an eligible entering variable that keeps the dual step dual-feasible; BFRT only
//! *lengthens* a step through bound flips it can prove valid. Neither changes the optimum, only the
//! pivot path and count (REQ-CORRECT-05).

use crate::simplex::DualRatioConfig;

/// The dual leaving-step (CHUZC) rule (ADR 0002 pluggable strategy). Selected as a **type** parameter
/// of the solver and dispatched statically on the per-pivot hot path.
///
/// Phase 3 (#819) exposes the rule's **identity** — its associated tuning [`Config`](Self::Config)
/// and the monomorphized [`USES_BOUND_FLIP`](Self::USES_BOUND_FLIP) discriminant the driver gates on.
/// The behavioural `choose`/`apply` methods move onto this trait once the driver methods take a
/// borrowed `SimplexCore` rather than `&mut self` over everything (#1034 Phase 4 moved the state; the
/// methods follow).
pub trait DualRatioTest {
    /// The rule's compile-time tuning, defaulting field-by-field to the carry's `const`s so an unset
    /// config is byte-identical to the shipped default ([`DualRatioConfig`] for BFRT; `()` for the
    /// textbook test, which has none).
    type Config: Default + Clone;

    /// Whether this rule takes the BFRT **long step** (bound flips + pivot-growth guard). The driver
    /// takes the long-step CHUZC path **iff** this is `true`; `false` selects the exact
    /// smallest-ratio textbook path. Replaces the runtime `opts.dual.ratio.bound_flip` branch with a
    /// monomorphized constant, so the hot loop carries no branch.
    const USES_BOUND_FLIP: bool;
}

/// The exact smallest-ratio dual ratio test (with the #359 largeAlpha band): one pivot per iteration,
/// no bound flips. The #137 spine baseline and the BFRT oracle.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualTextbookRatio;

impl DualRatioTest for DualTextbookRatio {
    type Config = ();
    const USES_BOUND_FLIP: bool = false;
}

/// The #140/#582 bound-flipping ratio test — the dual long step that flips boxed nonbasics across
/// their range in one iteration (plus the #359 pivot-growth guard). The shipped carry; tuned by
/// [`DualRatioConfig`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DualBfrtRatio;

impl DualRatioTest for DualBfrtRatio {
    type Config = DualRatioConfig;
    const USES_BOUND_FLIP: bool = true;
}
