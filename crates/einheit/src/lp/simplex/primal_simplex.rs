//! The **primal simplex backend** — the primal driver's own strategies and state (Phase 4).
//!
//! [`PrimalSimplex`] is the half of a primal pivot that the [`SimplexCore`] deliberately does not
//! know about: the entering-variable rule ([`Pricing`] — Devex / Dantzig, with its reference frame),
//! the leaving-variable rule ([`RatioTest`] — with its EXPAND working tolerance), and the per-pivot
//! views those two are handed (the by-row basic-value/box triple the [`RatioView`] borrows, the
//! reduced-cost and nonbasic-status arrays the [`PriceView`] borrows).
//!
//! Pairing it with a core is what makes a primal solve a *composition* rather than a monolith:
//! Its pricer and ratio test are components resolved once per solve (`Box<dyn Pricing + Send>`,
//! `Box<dyn RatioTest + Send>`); the shipped pair is `Devex` and `Harris` (ADR 0002 (Pluggable
//! strategies)).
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
pub(super) struct PrimalSimplex {
    /// The pluggable entering-variable rule (Dantzig / Devex), maintaining its own per-pivot state
    /// (ADR 0002 (Pluggable strategies), pricing).
    pub(super) pricer: Box<dyn Pricing + Send>,
    /// The pluggable leaving-variable rule (Standard baseline) (ADR 0002 (Pluggable strategies)).
    pub(super) ratio: Box<dyn RatioTest + Send>,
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
    /// **The `±` column pairs the long-step ratio test flips through**
    /// (`Options::primal_long_step`): `pair[k]` is the variable whose column is the negation of
    /// `k`'s, `u32::MAX` when `k` has none; empty when the path is off. On a dual form these are
    /// the `z⁺_j`/`z⁻_j` pairs pricing one primal column's two bounds, and a basic member driven
    /// to zero can hand its row to its partner instead of leaving — the mirror of the
    /// bound-flipping dual ratio test's flip. The pair's slope weight is read off the costs
    /// (`cost[k] + cost[pair[k]]`, the primal column's width), never stored.
    pub(super) pair: Vec<u32>,
    /// Breakpoint scratch for the long-step ratio test: `(t, row)`, sorted per call.
    pub(super) breakpoints: Vec<(f64, u32)>,
    /// The rows the long step flipped, per call.
    pub(super) flipped_rows: Vec<usize>,
    /// A dense unit column, length `m`, for a flip's factorization update (`−e_i`).
    pub(super) flip_col: Vec<f64>,
    /// Pair flips this solve took (a firing observable, `Solution::primal_pair_flips`).
    pub(super) pair_flips: u64,
    /// **The right-hand-side perturbation** (`Options::primal_rhs_perturb_base`), per row: what was
    /// added to the row's logical's bounds (and its parked value) at phase-2 entry, stripped at
    /// optimality. Empty when none is live. On the dual form this is the default cost perturbation
    /// seen from the other side: the same numbers on the same quantities.
    // **The right-hand-side perturbation** (`Options::primal_rhs_perturb_base`), per row: what
    // was added to the row's logical's bounds (and its parked value) at phase-2 entry, stripped
    // at optimality. Empty when none is live. On the dual form this is the carry's cost
    // perturbation seen from the other side: the same numbers on the same quantities.
    pub(super) rhs_perturb: Vec<f64>,
    /// Rows this solve perturbed (a firing observable, `Solution::primal_rhs_perturbed`).
    pub(super) rhs_perturbed: u64,
    /// **Exact primal steepest-edge weights** (`Options::primal_steepest_edge`), length `ntot`,
    /// maintained by the Forrest–Goldfarb recurrence from the pivot row and one extra BTRAN a
    /// pivot, seeded by the caller (`set_primal_pse_weights`) or at 1. Two frames, told apart by
    /// [`pse_y`](Self::pse_y): with the mask empty, `γ_k = 1 + ‖B⁻¹a_k‖²` — the norm over every
    /// basic position; with the mask set, `γ_k = ‖(B⁻¹a_k)_Y‖² + [k ∈ Y]` — the norm over the
    /// basic positions the `Y` columns hold, plus the unit entry a `Y` column carries — which on
    /// the dual form is exactly the primal's dual steepest-edge weight of the row the column's
    /// primal counterpart is basic in (its restriction to the slack part), so the child prices
    /// as the shipped child does. Empty when the path is off; the pricer's own weights are then
    /// the frame.
    pub(super) pse_weight: Vec<f64>,
    /// The restricted frame's `Y` columns (`set_primal_pse_mask`), length `ntot`; empty for the
    /// full norm.
    pub(super) pse_y: Vec<bool>,
    /// Scratch for the steepest-edge update's `w = B⁻ᵀ v`, length `m`.
    pub(super) pse_w: Vec<f64>,
    /// Scratch for `v` — the entering column `B⁻¹a_q` restricted to the `Y` positions (a copy
    /// under the full norm), length `m`.
    pub(super) pse_v: Vec<f64>,
    /// **Visited-basis taboo**, the primal mirror of the dual's: an order-independent hash of the
    /// basic column set, kept current per pivot by XOR (`column_hash`), and the hashes phase 2 has
    /// visited since its entry or the last refactorization. A basis change that would revisit a
    /// basis on the iteration right after another revisit is a live cycle (the discriminator HiGHS
    /// uses, Gill, Murray, Saunders & Wright 1989): its entering variable is masked from pricing
    /// until the next pivot.
    pub(super) cycle_hash: u64,
    pub(super) cycle_visited: std::collections::HashSet<u64>,
    /// The iteration of the last revisit, `None` before the first.
    pub(super) cycle_last: Option<u64>,
    /// The pricing mask, length `ntot` once phase 2 has run, and the variables it holds.
    pub(super) cycle_taboo: Vec<bool>,
    pub(super) cycle_masked: Vec<usize>,
    /// The exchanges `(leaving, entering)` a detected cycle took, refused again whenever they
    /// come up until the next refactorization (HiGHS keeps the same list of bad basis changes):
    /// a cycle through several pairs of identical columns otherwise moves on to the next pair
    /// each time one is masked.
    pub(super) cycle_bad: Vec<(usize, usize)>,
    /// Cycles broken (`Solution::primal_cycle_breaks`).
    pub(super) cycle_breaks: u64,
    /// The true bounds of the basic variables phase 1 or phase 2 widened at a stall,
    /// `(variable, lo, hi)`; empty when none are widened.
    pub(super) stall_bounds: Vec<(usize, f64, f64)>,
    /// Whether the widened bounds are phase 1's, which restores them before it returns.
    pub(super) phase1_widened: bool,
    /// Stalls phase 1 and phase 2 broke by widening bounds (`Solution::primal_stall_perturbations`).
    pub(super) stall_perturbations: u64,
    /// The pivot threshold the factorization was last rebuilt at before phase 1 read a minimum
    /// with an uncertified residual: `0.0` until the first such minimum. Phase 1 rebuilds at a
    /// stricter threshold while the factorization can still escalate it, and gives the verdict
    /// only once it cannot.
    pub(super) phase1_verdict_threshold: f64,
}
