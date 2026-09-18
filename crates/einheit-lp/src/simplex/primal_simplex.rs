//! The **primal simplex backend** — the primal driver's own strategies and state (Phase 4).
//!
//! [`PrimalSimplex`] is the half of a primal pivot that the [`SimplexCore`] deliberately does not
//! know about: the entering-variable rule ([`Pricing`] — Devex / Dantzig, with its reference frame),
//! the leaving-variable rule ([`RatioTest`] — with its EXPAND working tolerance), and the per-pivot
//! views those two are handed (the by-row basic-value/box triple the [`RatioView`] borrows, the
//! reduced-cost and nonbasic-status arrays the [`PriceView`] borrows).
//!
//! Pairing it with a core is what makes a primal solve a *composition* rather than a monolith:
//! `PrimalSimplex<Devex, Standard>` names the shipped primal composition as a type, and swapping
//! either parameter is a type substitution, not a runtime flag (ADR 0002 (Pluggable strategies)).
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
//! The primal driver's methods still live on `impl Solver` (`primal.rs`) and reach this state through
//! `self.primal`, so no floating-point operation moves and the split is byte-identical by
//! construction (refactor-gate).

use super::*;

/// The primal driver's own strategies and per-pivot views — everything a primal pivot needs that is
/// not in the shared [`SimplexCore`]. See the [module docs](self).
pub(super) struct PrimalSimplex<P: Pricing, R: RatioTest> {
    /// The pluggable entering-variable rule (Dantzig / Devex), maintaining its own per-pivot state
    /// (ADR 0002 (Pluggable strategies), pricing).
    pub(super) pricer: P,
    /// The pluggable leaving-variable rule (Standard baseline) (ADR 0002, ratio-test).
    pub(super) ratio: R,
    /// Per-row basic-variable value / box, length `m`; refilled each ratio test so the [`RatioView`]
    /// borrows contiguous slices indexed by basis row (vs the driver's per-variable arrays indexed
    /// by variable). Reused to avoid per-iteration allocation.
    pub(super) basic_value_buf: Vec<f64>,
    pub(super) basic_lower_buf: Vec<f64>,
    pub(super) basic_upper_buf: Vec<f64>,
    /// Reduced costs `d_k` for the pricer's [`PriceView`], length `ntot`; refilled each pricing.
    pub(super) reduced_buf: Vec<f64>,
    /// Nonbasic-status view for the pricer, length `ntot`; `None` for basic, refilled each pricing.
    pub(super) status_view: Vec<Option<pricing::NonbasicAt>>,
    /// **Maintained reduced costs** (`Options::primal_price_maintained`), length `ntot`: `d_k =
    /// c_k − yᵀa_k` kept current across pivots from the pivot row (`d_j −= d_q · α'_j` over the
    /// row's support, `α'` the post-pivot row), refreshed from scratch after a refactorization.
    /// Unscaled; the pricer's view scales by `tol / dual_tol[k]` at the read. Empty when the
    /// path is off.
    pub(super) d: Vec<f64>,
    /// The **infeasibility list** the maintained path prices from: the nonbasic variables whose
    /// reduced cost was wrong-signed for their side when last written. Membership only changes
    /// where `d` changes, so it is fed by the update and compacted lazily at the read.
    pub(super) infeas: Vec<u32>,
    /// Per-variable membership mark for `infeas` (0/1), length `ntot`.
    pub(super) infeas_mark: Vec<u8>,
}
