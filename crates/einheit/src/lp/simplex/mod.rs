//! The simplex driver: solve a [`Model`] to a proven optimum / infeasible / unbounded.
//!
//! Milestone 1–2 is a **bounded-variable primal simplex** on the augmented system
//! `[A | -I]` (one logical/slack per row, the slack basis as the trivial start), two-phase
//! (phase 1 drives out bound infeasibility), with a baseline **Dantzig** pricing rule and a
//! standard ratio test plus a Bland anti-cycling fallback. Correctness first — sparse LU, the
//! dual driver, Devex pricing, and warm-start are later milestones and stay behind interfaces
//! (ADR 0002 (Pluggable strategies)).
//!
//! ## Formulation
//!
//! We solve the **standard computational form**: variables are split into `n` *structural*
//! columns `x` and `m` *logical* (slack) columns `s`, one per row, tied together by
//! `s = A x` — i.e. the augmented equality system `A x − I s = 0`. Every variable `k` carries a
//! box `[lo_k, hi_k]`: the structural boxes are the column bounds, the logical boxes are the row
//! bounds. This turns every constraint kind (`≤ ≥ = ` ranged) into the same shape and makes the
//! all-logical basis (`s` basic, `x` at a bound) a trivial starting basis.
//!
//! Each iteration solves two systems against the basis `B` (the columns of `[A | −I]` for the
//! basic variables): **FTRAN** `B d = a_q` for the entering column and **BTRAN** `Bᵀ y = c_B` for
//! the duals. These go through the pluggable [`Basis`] seam (ADR 0002 (Pluggable strategies)): the
//! factorization is a component resolved once per solve, called once per solve operation. The
//! milestone 3 default is a **sparse LU** with Markowitz threshold pivoting and a product-form eta
//! update ([`SparseLu`]); the milestone 1–2 dense `B⁻¹`
//! ([`DenseInverse`](crate::lp::basis::DenseInverse)) remains behind the same seam as a reference.

use crate::lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};
use crate::lp::compensated::Compensated;
use crate::lp::dual_pricing::DualPricer;
use crate::lp::orchestrator::{Serial, SolveOrchestrator};
use crate::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use crate::lp::pricing::{self, Devex, PivotInfo, PriceView, Pricing};
use crate::lp::ratio_test::{self, Harris, LeaveAt, RatioTest, RatioView};
use crate::lp::scaling::{GeometricMean, Scaler};
use crate::lp::solution::{
    BasisStatus, NodeShapeRoute, PhaseBreakdown, PhaseStats, Solution, Status, StopReason,
};
use crate::model::{Model, Sense};

/// FTRAN-residual tolerance that triggers an early refactorize (refactorize when
/// `‖Bx − a‖` grows past a tolerance). When the entering column's recovered residual
/// `B·(B⁻¹a_q) − a_q`, row by row past the rounding its own arithmetic can carry
/// ([`SimplexCore::ftran_residual`]), exceeds this, the product-form eta chain has drifted enough
/// to risk misleading the ratio-test (a long chain can otherwise drift into a *false* unbounded
/// declaration on ill-conditioned bases), so we rebuild the factorization. This is the
/// conditioning-adaptive replacement for a fixed eta-count cap: well-conditioned instances run a
/// long, cheap chain; ill-conditioned ones refactorize early. `1e-7` matches the feasibility scale.
/// The rounding floor matters only where a row's terms are large: a column whose products reach
/// `1e10` carries rounding past an absolute `1e-7` that no rebuild removes — on the dual form of
/// a tall node LP that read was a rebuild every four pivots, nearly all of them leaving the
/// residual where it was.
const REFACTOR_RESIDUAL_TOL: f64 = 1e-7;

/// How often (in pivots) to measure the FTRAN residual. **Every pivot** — on ill-conditioned bases
/// the eta chain can drift past tolerance within a handful of pivots, and a stale `col` then
/// misfires the ratio test into a *wrong* status (false infeasible/unbounded). Correctness is
/// existential, so we check every iteration; the residual is a sparse `B·col` product (cost on the
/// order of one FTRAN), and skipped entirely while the eta chain is too short to have drifted (see
/// [`Solver::refactorize_if_drifted`]). Since
/// ADR 0020 (the alpha cross-check is the dual spine's drift signal) the **dual simplex defaults
/// away from this sweep** to the O(1) alpha cross-check ([`Options::drift_check`],
/// [`NUMERICAL_TROUBLE_TOL`]); the residual sweep remains the primal loops' guard and the dual's
/// `lp.simplex.solves.drift_check = false` setting.
// How often (in pivots) to measure the FTRAN residual. **Every pivot** — on ill-conditioned bases
// (greenbea) the eta chain can drift past tolerance within a handful of pivots, and a stale `col`
// then misfires the ratio test into a *wrong* status (false infeasible/unbounded). Correctness is
// existential, so we check every iteration; the residual is a sparse `B·col` product (cost on the
// order of one FTRAN), and skipped entirely while the eta chain is too short to have drifted (see
// [`Solver::refactorize_if_drifted`]). Since ADR 0020 (the alpha cross-check is the dual spine's drift signal) the **dual spine defaults away from this
// sweep** to the O(1) alpha cross-check ([`Options::drift_check`], [`NUMERICAL_TROUBLE_TOL`]);
// the residual sweep remains the primal loops' guard and the dual's `lp.simplex.solves.drift_check = false` A-arm.
const RESIDUAL_CHECK_EVERY: u64 = 1;

/// Don't bother measuring the residual until the eta chain is at least this long — a freshly
/// refactorized basis (few etas) has negligible drift, so the check is pure overhead there. This
/// keeps the common case (short chains right after a refactorize) free.
const RESIDUAL_CHECK_MIN_ETAS: usize = 4;

/// **alpha cross-check tolerance** — 1e-7, the relative
/// disagreement between the pivot element computed row-wise (`α_row = ρᵀa_q` from the pivot-row
/// projection) and column-wise (`α_col = (B⁻¹a_q)_p` from the entering FTRAN) past which the eta
/// chain is declared drifted and the basis refactorized (its update-verify check →
/// its reinvert-on-numerical-trouble rule, the same threshold-pivoting escalation HiGHS runs).
/// Applied in the division-free multiply form
/// `||α_col| − |α_row|| > tol · min(|α_col|, |α_row|)`, which matches HiGHS's `diff / min > tol`
/// on every edge: both-zero → no trouble (NaN compare in HiGHS, `0 > 0` here — the zero pivot is
/// refused downstream by `ZERO_PIVOT` anyway); one-zero → trouble (∞ in HiGHS, `diff > 0` here).
/// Used by the dual spine when [`Options::drift_check`] is on, in place of the per-pivot
/// [`SimplexCore::ftran_residual`] sweep.
const NUMERICAL_TROUBLE_TOL: f64 = 1e-7;

/// **Threshold-pivoting escalation window** (`Options::pivot_threshold_escalation`). HiGHS runs
/// the same escalation, gated on fewer than 10 basis updates since the last rebuild. The α
/// cross-check firing with fewer than this
/// many etas since the last rebuild is read as an unstable *factor* rather than eta drift, and the
/// LU's τ is escalated for the rebuild that follows. **Provisional**: HiGHS's constant, adopted
/// unfitted.
const PIVOT_ESCALATION_UPDATE_WINDOW: usize = 10;

/// **Dual steepest-edge** weight floor: the rank-1 update can drive a
/// reference weight `wᵢ` arbitrarily small, and dividing the infeasibility by a near-zero norm would
/// over-prefer a numerically fragile leaving row. Clamp every updated weight to this tiny positive
/// floor — the same floor HiGHS holds its own weights to.
const DSE_MIN_WEIGHT: f64 = 1e-4;

/// **The eta-chain memory guard** the count budget becomes when the drift-triggered rebuild is
/// armed (`Options::rebuild_on_drift`): a bound on the eta file's length, not a cadence — the
/// rebuild is decided by the synthetic clock (ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)) and by the periodic `x_B` resync's
/// measured drift, and this guard only stops a chain that neither has stopped. The field's
/// update limit is of this order (HiGHS refactorizes after 5000 updates at the latest). The
/// shipped count budget (`DEFAULT_ETA_BUDGET`, 200) stays where the arm is off: the June 2026
/// read found it load-bearing on ill-conditioned bases as a de-facto drift bound, which is the
/// bound the drift trigger makes explicit.
pub const ETA_CHAIN_GUARD: usize = 4000;

/// **Dual steepest-edge** weight-acceptance ratio for the CHUZR **write-back-on-select** drift control,
/// the same ratio HiGHS accepts a candidate row's cheap weight at. When a candidate leaving row `p` is chosen, its cheap weight is
/// validated against the **exact** `‖B⁻ᵀeₚ‖² = ρᵀρ` formed from the selection BTRAN (already computed —
/// free): accept iff `cheap ≥ DSE_ACCEPT_RATIO · exact`; otherwise the cheap weight had rotted
/// *too small* (so the row looked over-attractive), so write back the exact weight and **re-choose**.
/// This is HiGHS's *entire* DSE drift control — there is **no** whole-vector weight recompute anywhere (HiGHS keeps
/// a weight-error diagnostic stat, but it is never read in its own solve path either; the two reinvert
/// triggers are non-DSE). Rotted non-pivotal weights self-correct because a collapsed weight wins
/// selection, gets validated, and is overwritten.
pub(crate) const DSE_ACCEPT_RATIO: f64 = 0.25;

/// **DSE weight-rot guard — divergence trigger**, the steepest-edge analogue of HiGHS's own
/// Devex weight-rot ratio bound (`= 3`). HiGHS triggers an exact
/// whole-vector weight recompute when the *worst* per-CHUZR ratio between the cheap (updated) weight and
/// its exact `ρᵀρ` exceeds this. Our reference weights are **norms-squared**, so the linear ratio bound
/// `3` is squared here: `max(updated/exact, exact/updated) > 9`. The accept-threshold
/// ([`DSE_ACCEPT_RATIO`]) already forms both quantities per candidate, so this is **free** to observe —
/// it catches the *broad* rot (many rows drifted at once) the lazy per-row write-back cannot, which is
/// what storms `greenbea`/`25fv47`.
///
/// **9 → 30 (ADR 0029 (relax the DSE divergence trigger 9 → 30)).** The `3² = 9` derivation above
/// matches a Devex ratio bound squared, but there that bound selects a Devex fallback, not an
/// `m`-BTRAN sweep. Ours fires a full recompute, so the same threshold buys a far more expensive
/// reaction, and 9 is twitchy: it drives several times more re-chooses and recomputes than 30.
///
/// The value sits on a measured plateau, not a fitted point: around `30` the counters do not
/// change, and well above it over-relaxing lets rot accumulate until it triggers anyway, more
/// expensively. 30 is the conservative end of the flat region.
/// `lp.simplex.method.dual.pricing.steepest.divergence_max = 9` restores the earlier value.
///
/// **Off since ADR 0083 (the DSE divergence reset is removed: the field's weight schedule): the
/// reset never fires.** The recurrence is the standard one, and the standard escape from a diverged
/// weight is a Devex fallback, not a sweep; the divergence reset was our own rot guard, and on some
/// models it dominated the solve with all-row recomputes. The per-CHUZR exact write and the
/// refactorize sweep are the whole schedule.
/// `lp.simplex.method.dual.pricing.steepest.divergence_max = 30` restores the reset; the constant
/// stays a seam.
// **9 → 30 (ADR 0029 (relax the DSE divergence trigger 9 → 30)).** The `3² = 9` derivation above matches HiGHS's *Devex* ratio bound squared,
// but HiGHS pairs that bound with a schedule that **never recomputes at all** — the trigger there
// selects a Devex fallback, not an `m`-BTRAN sweep. Ours fires
// a full recompute, so the same threshold buys a far more expensive reaction, and 9 turned out to
// be twitchy: on `degen3` it drove **43 re-chooses and 8 recomputes** where 30 needs **10 and 6**.
// Ship-gate Sprint **0.9643**, Cruise **0.9716**, same-optimum every cell.
//
// The value is a measured plateau, not a fitted point. `20` does not win (Cruise 1.0054), `30` and
// `45` both do (0.9716 / 0.9679), and at `30` vs `60` degen3's counters are **identical** — a
// threshold effect, not a pivot-path roll. `60` is past the plateau: `25fv47` regresses there
// (13 → 16 recomputes, 2767 → 2927 iterations), because over-relaxing lets rot accumulate until it
// triggers anyway, more expensively. 30 is the conservative end of the flat region.
// `lp.simplex.method.dual.pricing.steepest.divergence_max = 9` reaches the pre-flip carry.
//
// **Off since ADR 0083 (the DSE divergence reset is removed: the field's weight schedule), 2026-09-04: the reset never fires.** HiGHS never recomputes its DSE
// weights mid-solve — its recurrence is ours byte for byte and its escape from a diverged weight
// is a Devex fallback, not a sweep — so the divergence reset was our own rot guard, and on woodw
// it was 85% of the solve: 189 all-row recomputes in 1,090 pivots on a 703-row model. With it
// gone woodw solves in 0.040 s from 0.291 s at 3% more pivots; pilot87, where its 28 firings were
// paying, takes 7% longer (the filed debt). Tempo ABBA 0.9920 against the run's own null
// [0.9946, 1.0056], obj_ok 39/39, 37 of 39 cells pivot-identical. The per-CHUZR exact write and
// the refactorize sweep are the whole schedule. `lp.simplex.method.dual.pricing.steepest.divergence_max = 30` reaches the pre-flip
// carry; the constant stays a sweep seam.
pub(crate) const DSE_DIVERGENCE_RATIO_MAX: f64 = f64::INFINITY;

/// **sustain — minimum row count to arm the trusted-recurrence schedule.** The burden sustain
/// removes is the exact recompute's `m` BTRANs per reset, so the saving scales with `m`: below a
/// few hundred rows the whole recompute schedule costs almost nothing, while the risk — path
/// perturbation on a knife-edge degenerate bound-flip phase 1 — is size-independent. So a small-`m`
/// solve would arm pure risk for no saving; below this bar sustain leaves the solve byte-identical
/// to the default. Static and per-instance provable (the zero-fire guarantee needs no runtime
/// counterfactual).
// **sustain — minimum row count to arm the trusted-recurrence schedule.** The burden sustain
// removes is the exact recompute's `m` BTRANs per reset, so the prize scales with `m`: below a few
// hundred rows the whole carry recompute schedule costs ~nothing (csched007, `m = 347`: 31
// recomputes ≈ 10.8k tiny BTRANs) while the risk — path perturbation on a knife-edge degenerate
// bound-flip phase 1 (measured: csched007-ON phase-1 2637 → 6685 iters under sustain, the same
// lottery every DSE-adjacent lever loses there) — is size-independent. So a small-`m` solve arms
// pure risk for no prize; below this bar sustain leaves the solve byte-identical to the carry.
// Placed between the largest measured no-prize members (csched007 `m = 347` lottery-loss; neos17
// `m = 486` a STABLE +6.3% ABBA regression on a ~3k-BTRAN prize; scfxm2 `m = 542` a wash) and the
// smallest measured beneficiary (25fv47 `m = 738`, ABBA 0.823 ON) — margins 58 below / 138 above,
// not a knife-edge fit. Static and per-instance provable (the certification's zero-fire guarantee
// needs no runtime counterfactual). Re-examine on the longer tiers.
pub(crate) const DSE_SUSTAIN_MIN_ROWS: usize = 600;

/// **DSE weight-rot guard — periodic-reset floor** (a *rare* safety net, **not** the primary cadence).
/// The divergence trigger ([`DSE_DIVERGENCE_RATIO_MAX`]) is the responsive layer; this periodic floor is
/// only the backstop against slow, broad rot that never spikes any single candidate past the ratio.
///
/// **Why this is far larger than HiGHS's own periodic-reset floor of 25 iterations.** HiGHS's layer-2
/// periodic reset rebuilds the *Devex reference framework* — a cheap reset-reference-weights-to-`1` memset.
/// Our recompute is an **exact** `‖B⁻ᵀeᵢ‖²` pass: `m` BTRANs ([`recompute_dse_weights`](Self::recompute_dse_weights)),
/// orders of magnitude more expensive. Firing *that* every 25 pivots is what made smart-wall-NEGATIVE
/// (`greenbea` `376` recomputes ≈ `900k` BTRANs, `4.16→20.98s`).
/// **CORRECTION (2026-08-11).** This docstring previously claimed *"HiGHS keeps its exact m-BTRAN
/// recompute on the refactorize cadence (its layer 3) — and so do we"*. **HiGHS does no such thing.**
/// Verified against HiGHS's own source: its DSE weight recompute runs at solve initialization and
/// in a debug-only path, and nowhere else. There is **no mid-solve full
/// recompute in HiGHS's production path at all**; when its weights drift or DSE turns out to be
/// expensive, it switches DSE→Devex. The claim mattered because it
/// was the in-code justification for this constant, so an implementer reading only the source would
/// conclude our schedule matches the field winner's when it is the opposite of it.
///
/// What is true by default: [`refactorize_basis`](Self::refactorize_basis) recomputes the weights
/// on every from-scratch rebuild (~every `DEFAULT_ETA_BUDGET` pivots) — but only while `sustain` is
/// inactive, i.e. below [`DSE_SUSTAIN_MIN_ROWS`]. The periodic floor here is set well **above**
/// that rebuild cadence, so in a normal sub-`DSE_SUSTAIN_MIN_ROWS` solve the refactorize-tied
/// recompute resets the clock before this floor is reached, and the floor only fires if the basis
/// runs an unusually long stretch between refactorizes. Above the sustain bar both are off and the
/// **divergence trigger is the only reset**. The actual period is `max(this, m / RLV_DIVISOR)`.
// What is true of *our* carry: [`refactorize_basis`](Self::refactorize_basis) recomputes the weights on
// every from-scratch rebuild (~every `DEFAULT_ETA_BUDGET` pivots) — but only while `sustain` is
// inactive, i.e. below [`DSE_SUSTAIN_MIN_ROWS`]. The periodic floor here is set well **above** that
// rebuild cadence, so in a normal sub-`DSE_SUSTAIN_MIN_ROWS` solve the refactorize-tied recompute
// resets the clock before this floor is reached, and the floor only fires if the basis runs an
// unusually long stretch between refactorizes. Above the sustain bar both are off and the **divergence
// trigger is the only reset** — which is what fires the 22 ms recomputes measured at `m = 5998`.
// The actual period is `max(this, m / RLV_DIVISOR)`.
const DSE_RECOMPUTE_PERIOD_MIN: u64 = 250;

/// **DSE weight-rot guard — relative-period divisor.** The periodic-reset cadence is
/// `max(DSE_RECOMPUTE_PERIOD_MIN, m / DSE_RECOMPUTE_PERIOD_DIVISOR)`. Set so the relative term only
/// overrides the floor on very large bases (`m > 250 · DIVISOR`), keeping the periodic recompute a rare
/// backstop above the refactorize cadence rather than a per-`m/100`-pivot exact m-BTRAN storm.
const DSE_RECOMPUTE_PERIOD_DIVISOR: u64 = 25;

/// Safety cap on CHUZR write-back **re-choices** per dual iteration, as a multiple of `m`. Each
/// write-back strictly *raises* the rejected row's weight to its exact `ρᵀρ` (reject ⇒ cheap `<`
/// exact), so a given row is rejected at most once before its weight is exact — the loop provably
/// terminates in `≤ m` re-choices. The cap must therefore be `≥ m`, or it truncates the correction and
/// accepts a still-rotted row (measured: a cap of `10` made `25fv47` 61 570 iters vs `4 625` uncapped —
/// our solves drift far more than HiGHS's, so MANY rows can be rotted at once and the write-back must
/// run to completion). Set to `2·m` as a pure paranoia backstop against a round-off corner; it should
/// never bind.
pub(crate) const DSE_MAX_RECHOOSE_PER_M: u32 = 2;

/// How far from the end of the eta budget to start the per-pivot x_B resync.
/// The x_B resync threshold is computed per-solve as `budget.saturating_sub(XB_RESYNC_MARGIN)`
/// (i.e. the last `XB_RESYNC_MARGIN` pivots before any forced rebuild), so the guard is budget-
/// relative rather than a fixed constant:
///
/// | budget | threshold | resyncs/window |
/// |--------|-----------|---------------|
/// | 200 (default) | 190 | ~10 |
/// | 150 (greenbea's eta-150 false-Infeasible case) | 140 | ~10 |
/// | 50 (tight, diagnostic) | 40 | ~10 |
///
/// The incremental `x_B` update (`x_B ← x_B − t·dir·col`) accumulates round-off as the chain grows,
/// and a budget-relative threshold fires only near the budget boundary where that drift is worst
/// rather than midway through the chain, paying O(m) per pivot unnecessarily.
///
/// **The drift is real and the guard's original correctness claim is not** (measured 2026-09-10,
/// the drift census below). Measured at every firing, the maintained vector's largest per-row error
/// against the from-scratch solve reaches **19.6 on pilot87** — eight orders above the primal
/// feasibility tolerance — and 3.8e-2 on greenbea. But no wrong answer follows from it in anything
/// reachable: nine ill-conditioned Netlib models all stay Optimal at their own objective with the
/// guard disabled, as do 150 greenbea configurations spanning both drivers, three factorize
/// backends, five Markowitz limits and five eta budgets — **including the configuration this
/// comment used to name as the case the guard prevents**. The record that case came from says the
/// resync never closed it: the failure was a lottery over floating-point streams on the primal
/// phase-1 declaration path, and the failing run resynced 6,174 times in 10,277 iterations and
/// still misdeclared. What the guard measurably does is move the pivot path in both directions —
/// `pilot` takes 1,976 iterations with it and 4,411 without, pilot87 11,208 with and 8,865 without.
///
/// And the drift is absent exactly where the guard is expensive: on ken-18 and stormg2-125 it fires
/// 10,023 times to replace a drift that never reaches **1.3e-11**, which cannot move a decision
/// taken at 1e-7. `Solution::xb_lc_drift_max` and `xb_lc_drift_buckets` (feature `stats`) are the
/// measurement; a conditional cadence is the open follow-up.
///
/// **50 → 10
/// (ADR 0024 (route node-root LPs by structural shape (raw 2-entry share + max row degree))).** The
/// margin and [`crate::lp::basis::sparse_lu`]'s eta budget were picked independently, and the
/// *ratio* they form is the guard's firing rate. At 50/200 it fired on **25% of every pivot**, each
/// call an `O(nnz(A))` nonbasic sweep plus a dense FTRAN. At 10 the window still covers the
/// drift-worst pivots at a fifth of the rate.
///
/// The response is flat between 5 and 25 rather than a knife edge, and **0 is worse than 10** — the
/// window is not pure overhead, it also saves the iterations that drift would otherwise cost.
/// `lp.simplex.resync.margin.pivots = N` overrides it; `50` restores the earlier value.
// **50 → 10 (ADR 0024 (route node-root LPs by structural shape (raw 2-entry share + max row degree))).** The margin and [`crate::lp::basis::sparse_lu`]'s eta budget were
// picked independently, and nobody had measured the *ratio* they form — which is the guard's firing
// rate. At 50/200 it fired on **25% of every pivot**, each call an `O(nnz(A))` nonbasic sweep plus a
// dense FTRAN, and the 2026-08-02 cost anatomy measured that costing 6–14% of wall on the four
// Cruise cells carrying 84% of the excess over HiGHS. At 10 the window still covers the drift-worst
// pivots at a fifth of the rate. Ship-gate: Sprint B/A **0.9160**, Cruise **0.9256**, same-optimum
// on every cell.
//
// The response is flat between 5 and 25 rather than a knife edge (Sprint 0.9246 at 5, per-iteration
// 0.945 at 25), and **0 is worse than 10** — the window is not pure overhead, it also saves the
// iterations that drift would otherwise cost. `lp.simplex.resync.margin.pivots = N` overrides it; `50` reaches the
// pre-flip carry.
pub(crate) const XB_RESYNC_MARGIN: usize = 10;

/// **Periodic short-chain `x_B` resync period.** Off the margin window above, the basic values are
/// recomputed from scratch every this many pivots. Named (it was an inline `64`) so the cadence pair
/// — the [`XB_RESYNC_MARGIN`] window plus this period — reads as one policy. No sweep seam yet: the
/// margin branch is the one with a public counter (`stats.xb_resyncs`), and a knob that cannot be
/// shown to have fired is not one worth shipping.
pub(crate) const XB_RESYNC_PERIOD: u64 = 64;

/// **Adaptive long-chain cadence — the largest run of firings the guard will skip**
/// ([`Options::resync_margin_adaptive`]). The guard doubles its skip run after every firing that
/// replaced a quiet drift and drops it to zero after one that did not, so this caps how far a
/// quiet model can back off: at `1024` a model whose drift never wakes the guard settles at
/// roughly one firing in a thousand.
///
/// The cap is what bounds how stale the *decision* can get, not how stale `x_B` can get — a skipped
/// firing leaves the refactorize-time recompute at the end of the eta chain untouched, so a skip's
/// exposure is exactly the exposure of `resync_margin_pivots = 0`, which reaches the same optimum. The
/// adaptive form is strictly tighter than that setting: it still fires on every pivot of the window
/// once a measurement says the drift is not quiet.
///
/// **Fitted on a synthetic corpus**, at the solve length where the cadence matters, because a
/// cadence constant's optimum is a function of solve length. The response is flat over `[1024,
/// 4096]` and worse on both sides.
///
/// `1024` over the equally-good `4096` on two tie-breaks that are arguments rather than
/// measurements: it sits on the plateau in both sweeps where `4096` has one reading, and a smaller
/// cap bounds how stale a decision can get — the risk a single-band corpus is least able to see.
// The cap is what bounds how stale the *decision* can get, not how stale `x_B` can get — a
// skipped firing leaves the refactorize-time recompute at the end of the eta chain untouched, so
// a skip's exposure is exactly the exposure of `resync_margin_pivots = 0`, which reached the same
// optimum on 39 Tempo cells, 150 greenbea configurations and nine ill-conditioned Netlib models
// (2026-09-10). The adaptive form is strictly tighter than that arm: it still fires on every
// pivot of the window once a measurement says the drift is not quiet.
//
// **Fitted on forge, 2026-09-12**, at the band the cadence's wins actually sit in (`climb`) rather
// than the default one — a cadence constant's optimum is a function of solve length. The first
// grid ran `1 … 1024` and was monotone to its own ceiling, which locates no optimum; extending it
// found the turn. Against an in-run identity null of 0.11% (three spellings of the same
// configuration), the response is flat over `[1024, 4096]` and worse on both sides — 16384 and
// 10^6 by 0.19% and 0.26%, and the previous value `64` by 0.5–0.65%, five times the null.
//
// `1024` over the equally-good `4096` on two tie-breaks that are arguments rather than
// measurements: it sits on the plateau in both sweeps where `4096` has one reading, and a smaller
// cap bounds how stale a decision can get — the risk a single-band corpus is least able to see.
// Confirmed on the held-out stream at `climb`: **8 of 9 instances** favour it over `64`, aggregate
// 0.63%. The `haul` rung does not separate the two (three instances of one family, signs mixed) —
// it confirms the cadence itself, at 0.83 against the carry.
pub(crate) const XB_ADAPTIVE_SKIP_CAP: u32 = 1024;

/// **What counts as a quiet drift**, as a fraction of [`Options::feasibility_tol`]: a firing that
/// replaced less than this much error is evidence the guard is not doing work on this model, and
/// the skip run grows. The margin below the tolerance is the whole safety story — the guard decides
/// on the *last* measurement, so the bar has to leave room for drift to grow between checks.
///
/// The models where the guard is expensive replace `1.3e-11` and below, and the models where it is
/// not replace `1e-4` and above. The two populations are separated by seven orders of magnitude, so
/// this bar is nowhere near either of them and its exact value is not delicate — which is why
/// `1/64` of the tolerance is a defensible starting point, though still a value to be fitted.
// Measured 2026-09-10: the models where the guard is expensive replace `1.3e-11` and below
// (ken-18, stormg2-125, degen3), and the models where it is not replace `1e-4` and above (25fv47,
// greenbea, pilot87). The two populations are separated by seven orders of magnitude, so this bar
// is nowhere near either of them and its exact value is not delicate — which is why `1/64` of the
// tolerance is a defensible starting point and still a **fitted value owed to the forge**
// (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate) — values are fitted there, never on a benchmark suite), not to the
// six models that motivated it.
pub(crate) const XB_ADAPTIVE_QUIET_FRACTION: f64 = 1.0 / 64.0;

/// **cost-perturbation** constants (HiGHS's cost-perturbation step and its near-optimality gate). The
/// perturbation is applied only when the basis is *not* near-optimal: fewer than
/// [`PERTURB_NEAR_OPTIMAL_COUNT`] primal infeasibilities **and** the worst below
/// [`PERTURB_NEAR_OPTIMAL_MAX`], as in HiGHS. Magnitude `base = perturb_multiplier · PERTURB_SCALE ·
/// max|c|`; per-column `xpert = (1 + rand)·(|c|+1)·base`, signed toward the variable's dual-feasible
/// bound. The RNG is seeded by [`PERTURB_SEED`] for reproducibility (ADR 0003 (Benchmark harness orchestration)).
const PERTURB_NEAR_OPTIMAL_COUNT: usize = 1000;
const PERTURB_NEAR_OPTIMAL_MAX: f64 = 1e-3;
const PERTURB_SCALE: f64 = 5e-7;
const PERTURB_SEED: u64 = 0x2545_F491_4F6C_DD1D;
/// The logicals' perturbation base under [`PerturbScope::All`]: `(0.5 − rand) · multiplier ·
/// 1e-12` — a tie-breaker far inside every tolerance, never a sign.
const PERTURB_LOGICAL_BASE: f64 = 1e-12;

/// **positive-edge — fixed RNG seed** for the random aggregate `wDual = Σ_{j∈D} ρ_j·A_j`
/// (reproducibility, ADR 0003 (Benchmark harness orchestration) — no wall-clock-dependent randomness). Each dual-degenerate nonbasic
/// column `j ∈ D` gets a deterministic pseudo-random weight `ρ_j = scaled(splitmix(PE_SEED ⊕ j))` in
/// `[−5e6, 5e6]`, summed into the row-space aggregate before the
/// single FTRAN. Distinct from [`PERTURB_SEED`] so the two RNG streams never alias.
const POSITIVE_EDGE_SEED: u64 = 0xA0F2_3C19_57BD_8E41;

/// **positive-edge — `ρ_j` magnitude**, the reference scale for the rule. The aggregate is a
/// *random* combination so any true component in the degenerate subspace survives with probability 1;
/// the exact scale does not change the classification (it would have to cancel against
/// [`POSITIVE_EDGE_EPS_COMPAT`] to round-off), so the reference value is kept for its known-good
/// interaction with the compatibility tolerance below.
const POSITIVE_EDGE_RHO_SCALE: f64 = 5e6;

/// **positive-edge — degeneracy tolerance**, the reference value for the rule: a nonbasic
/// variable counts as **dual-degenerate**
/// (in the set `D`) when `|d̄_j| ≤` this. These are where the zero-length dual steps live.
const POSITIVE_EDGE_EPS_DEGEN: f64 = 1e-4;

/// **positive-edge — compatibility tolerance**, the reference value for the rule: basic row `i`
/// is **compatible**
/// (its pivot is non-degenerate) when `|wDual[i]| <` this after the FTRAN. Too loose mislabels rows
/// compatible (re-introducing degenerate pivots); too tight finds none.
const POSITIVE_EDGE_EPS_COMPAT: f64 = 1e-5;

/// **positive-edge — refresh cadence**, a 100-pivot interval: the compatibility partition (and
/// the aggregate FTRAN behind it) is rebuilt at most once every this many pivots, so the one FTRAN
/// amortizes over ~100 iterations instead of per pivot. A from-scratch refactorize forces an early
/// rebuild (jump-detection — the partition is stale once `B⁻¹` changed wholesale).
const POSITIVE_EDGE_CADENCE: u64 = 100;

/// **positive-edge — default band/preference factor `psi`** used when [`PositiveEdgeConfig::enabled`]
/// is armed but [`PositiveEdgeConfig::psi`] is `None`. A compatible row is
/// preferred whenever its merit clears `psi · best_incompatible` — so smaller `psi` is more aggressive.
/// At `psi ≥ 1` the preference is off (pure DSE); the armed default is deliberately `< 1` so that
/// `dual_positive_edge: true` alone actually steers (the bit-identical-to-off config is `psi ≥ 1`).
const POSITIVE_EDGE_DEFAULT_PSI: f64 = 0.5;

/// **bound-flip post-handoff early-abandon floor.** The minimum post-handoff iteration budget the
/// bound-flip true-bounds `dual_phase2` is given before it abandons to the cost-shifting phase-1
/// fallback (`dual_phase1_bound_flip` arms `bound_flip_handoff_cap = max(ntot, this)`). Set well
/// above the healthy post-handoff convergence envelope with a wide margin, so a converging
/// bound-flip run is never abandoned; only the degenerate-grind pathology (assignment / QAP roots
/// that run far past it) trips it. Larger instances get the proportional `ntot` term instead.
// **bound-flip post-handoff early-abandon floor.** The minimum post-handoff iteration budget
// the bound-flip true-bounds `dual_phase2` is given before it abandons to the cost-shifting phase-1
// fallback (`dual_phase1_bound_flip` arms `bound_flip_handoff_cap = max(ntot, this)`). Set well above
// the entire broad-9's healthy post-handoff convergence envelope (the slowest healthy case is
// `80bau3b` at ~6.6k post-handoff iters, measured across the broad-9 roots) with a wide margin, so a
// converging bound-flip run is NEVER abandoned on the carry; only the degenerate-grind pathology
// (assignment / QAP roots that run far past it) trips it. Larger instances get the proportional
// `ntot` term instead. Tuned once against the measured grind / healthy split, not per-run.
const HANDOFF_ABANDON_FLOOR: u64 = 20_000;

/// **ADAPTIVE bound-flip abandon floor** — the tighter small-instance floor used by
/// [`Phase1Strategy::Adaptive`](options::Phase1Strategy::Adaptive) in place of
/// [`HANDOFF_ABANDON_FLOOR`]. Set just above the measured healthy post-handoff envelope (about 3.3k
/// post-handoff iterations), so a healthy bound-flip post-handoff loop still converges below the
/// `max(ntot, this)` window and is never abandoned (the fingerprint is identical to
/// `Conservative`), while small-`ntot` degenerate roots hand off to cost-shift far sooner than
/// under the 20000 floor. The ~1.5× margin guards that byte-identity; the fingerprint test is the
/// hard backstop.
// **ADAPTIVE bound-flip abandon floor** — the tighter small-instance floor used by
// [`Phase1Strategy::Adaptive`](options::Phase1Strategy::Adaptive) in place of [`HANDOFF_ABANDON_FLOOR`].
// Set just above the broad-9's *measured* healthy post-handoff envelope (the slowest healthy case is
// `greenbea` at 3322 post-handoff iters; the only case whose post-handoff count exceeds its own `ntot`
// is `25fv47`, 2833 > 2392) — so every `Flats` bound-flip post-handoff loop still converges below the
// `max(ntot, this)` window and is **never** abandoned (the fingerprint is identical to the
// `Conservative` carry), while the small-`ntot` degenerate roots (`csched007` `ntot` 2109, `qap10`
// 5970) hand off to cost-shift far sooner than the carry's 20000. The ~1.5× margin over 3322 guards
// the byte-identity against carry drift; the fingerprint gate is the hard backstop. Tuned once
// against the measured Flats / degenerate split, not per-run.
const ADAPTIVE_ABANDON_FLOOR: u64 = 5_000;

/// **crash pivot-stability floor.** A structural column is only seated basic in a free row
/// whose coefficient magnitude exceeds this — the classic threshold-pivoting guard that keeps the
/// crash basis well-conditioned (a near-zero pivot would make the from-scratch LU factor of the
/// crash basis ill-conditioned, or singular, forcing a repair that undoes the crash). The crash
/// picks the *largest*-magnitude free-row entry of each column, so this only rejects a column all of
/// whose free-row entries are numerically negligible (it stays a nonbasic at its bound, like the
/// all-logical start). Absolute, matching the feasibility scale — the network/difference-constraint
/// roots this targets carry ±1 incidence entries, orders of magnitude above it.
const CRASH_PIVOT_TOL: f64 = 1e-7;

/// **increment-2 node-shape selector — minimum 2-entry-column share.** The
/// [`node_shape_route`] detector routes a model to primal+crash only when at least this fraction of
/// its structural columns have exactly two nonzeros (the network-edge share — the field's
/// network-detection signal; a spanning-forest crash needs a majority of forest-edge columns). The
/// predictor validation clusters the crash winners at 0.72–1.00 and the crash losers /
/// carry-favorable shapes at ≤ 0.66 (`tr12-30`), so `0.70` sits in that gap. Necessary but **not
/// sufficient** — a random matrix (`rmatr100-p10`, 0.97 share) is network-like by this signal yet a
/// 28× crash *loss*, which is why the second clause ([`NODE_SHAPE_MAX_ROW_DEGREE`]) is required.
const NODE_SHAPE_MIN_2ENTRY_SHARE: f64 = 0.70;

/// **node-shape selector — maximum constraint-row degree.** The detector routes to primal+crash
/// only when **every** constraint row has at most this many structural nonzeros — i.e. the matrix
/// is uniformly sparse, a genuine network where the spanning-forest crash lands a near-optimal
/// vertex. The **true max** (not a percentile) is what matters: a model with a 0.97 2-entry share
/// and a 99th-percentile row degree of 3 can still carry one degree-100 coupling row that makes its
/// crash far slower — one dense row is enough to break the forest. Models where the crash helps
/// have max row degree ≤ 6, so `10` admits them with margin.
// **increment-2 node-shape selector — maximum constraint-row degree.** The detector routes to
// primal+crash only when **every** constraint row has at most this many structural nonzeros — i.e.
// the matrix is uniformly sparse, a genuine network where the spanning-forest crash lands a
// near-optimal vertex. The **true max** (not a percentile) is load-bearing: `rmatr100-p10` has
// 2-entry share 0.97 and 99th-percentile row degree 3, yet a single degree-100 coupling row makes
// its crash a 28× loss — one dense row is enough to break the forest. Every crash winner has
// max row degree ≤ 6; the losers and crash-hostile shapes (including the two wedge instances
// `seymour`/`uct-subprob`) all exceed it or fail the share clause, so `10` clears the winners with
// margin and rejects every validated loser/wedge with **zero false positives** across the node
// corpus + the Sprint/Cruise cross-section.
const NODE_SHAPE_MAX_ROW_DEGREE: u32 = 10;

/// Solve configuration: the pluggable-strategy selectors and the [`Options`] tunables struct.
/// Carved into [`options`]  — pure config, no solve logic — and re-exported flat so
/// `simplex::Options` / `simplex::Driver` keep their original paths.
mod options;
pub use dualize::{dual_form, solve_dualized};

/// Solve `lp` on its dual form with the loop [`Options::dualize_loop`] names: the `Dual` loop is
/// [`solve_dualized`] with `run` as the inner solve; the `Primal` loop is the small-basis child's
/// maintained primal simplex from the `z` basis ([`solve_dual_form_primal`]), falling back to the
/// `Dual` loop when that basis cannot be seated or the dual form cannot classify the result.
pub fn solve_dual_form<F: Fn(&Model) -> Solution>(lp: &Model, opts: &Options, run: F) -> Solution {
    if opts.dualize_loop == DualizeLoop::Primal
        && let Some(sol) = solve_dual_form_primal(lp, opts)
    {
        return sol;
    }
    dualize::solve_dualized(lp, run)
}

/// The dual-form root by the small-basis child's maintained primal loop from the `z` basis — one
/// `z` column per dual row, primal feasible for the dual form by construction and the shipped
/// root's slack-basis start seen from the other side, so no phase 1 runs. `None` when the form
/// cannot seat that basis or cannot classify the result (infeasible against unbounded); the
/// caller then solves the model another way. The solution is mapped back onto `lp`
/// (`Solution::dualized` is set).
#[must_use]
pub fn solve_dual_form_primal(lp: &Model, opts: &Options) -> Option<Solution> {
    small_basis::solve_root(lp, opts)
}
pub use options::{
    AbsorbGate, ChuzrSweep, DUAL_SMALL_PIVOT_REL, DebugSeams, Driver, DseConfig, DualConfig,
    DualPhase1Mode, DualRatioConfig, DualizeLoop, EdgeWeightMode, Options,
    PRESOLVE_AUTO_ROWS_THRESHOLD, PerturbScope, Phase1Strategy, PositiveEdgeConfig, PresolveMode,
    PrimalRatioTest, REFACTOR_CHURN_EVERY, REFACTOR_CHURN_WINDOW, REOPT_PIVOT_BUDGET_RATIO,
    REOPT_TAU_GUARD_MIN_PIVOTS, ReoptDualForm, ReoptEdgeWeight,
};

/// The **simplex core** — the driver-agnostic per-pivot machinery (model, basis statement, the
/// [`Basis`]/[`SolveOrchestrator`] seams, the reusable solve scratch, the counters), carved out of
/// the `Solver` monolith so a driver can be composed as a *type* rather than inherit every
/// strategy's state (Phase 4). State only in this phase — the methods still live on `Solver`,
/// so no float op moves and the carve is byte-identical.
mod core;
use self::core::SimplexCore;

/// The **primal backend** — `PrimalSimplex<P, R>`: the primal driver's own entering/leaving rules
/// and the per-pivot views they are handed, split off the `Solver` monolith so a primal composition
/// is a type (Phase 4). State only in this phase; the methods stay in `primal.rs`.
mod primal_simplex;
use primal_simplex::PrimalSimplex;

/// The **dual backend** — `DualSimplex`: the dual strategies' capabilities and the state the dual
/// driver maintains, split off the `Solver` monolith (Phase 4). State only; the methods stay in
/// `dual.rs` / `dual_ratio.rs` / `dse.rs`.
mod dual_simplex;
use dual_simplex::DualSimplex;

/// The dual strategies' capabilities, resolved once per solve from the run-time selectors.
mod dual_caps;

/// The dual pricer called through its interface, when it is not one of the loop's own.
mod pricer_interface;
use dual_caps::{DualCaps, DualStrategies, NativePricer};

/// The primal simplex driver — two-phase primal, pricing entry, primal ratio test — carved out of
/// the `Solver` loop. Shares `phase2`/`price`/`reduced_cost`/feasibility helpers with
/// the dual driver (`pub(super)`). Byte-identical move.
mod primal;

/// The dual simplex driver — phase 1/2, CHUZR, perturbation, reduced-cost maintenance — carved out
/// of the `Solver` loop. Byte-identical move.
mod dual;

/// The dual ratio test — smallest-ratio + large-alpha band +/BFRT long step and its
/// boxed-flip helpers — carved out of the dual driver. Byte-identical move.
mod dual_ratio;

/// Dual steepest-edge reference weights + positive-edge compatibility pricing, carved out of
/// the `Solver` driver. Additional `impl Solver` methods, byte-identical move.
mod dse;

/// Dual Devex reference-framework weights — the free-to-maintain alternative to the
/// steepest-edge norms, and the destination a DSE-affordability switch falls back to. Default-off.
mod devex;

/// The driver spine — the `run` dispatch plus the pivot/factorization plumbing both drivers share
/// (FTRAN/BTRAN, `apply_step`, refactorize triggers, basis-state maintenance, result packaging) —
/// carved out of the `Solver` loop. The primal/dual drivers reach the shared plumbing
/// through `pub(super)`. Byte-identical move.
mod driver;
mod dualize;

/// The LP<->B&B reoptimization entry (surfaces 1+2): dual warm-start a node relaxation
/// from a parent's basis statement + node bound overrides.
mod reopt;
pub use reopt::{LpReopt, WarmStart, reoptimize, reoptimize_primal};
/// The small-basis child: a warm re-solve carried onto the model's LP dual
/// (`Options::reopt_dual_form`).
mod small_basis;

/// Live progress from a solve: the report handed to [`Options::callbacks`].
mod progress;
pub use progress::{Progress, ProgressEvent, ProgressPhase};

/// Observers and controllers: the callbacks a solve reports to.
mod callbacks;
pub use callbacks::{Callbacks, Control, Controller, Observer, SearchEvent, SolveInfo};

/// Solve `lp` and return its [`Solution`].
///
/// Runs the built-in simplex with the components the run-time selectors on `opts` name: the dual
/// pricer (`edge_weight`), the dual ratio test (`dual.ratio.*`) and dual phase 1 (`dual_phase1`)
/// are resolved once, before the first pivot, and under `Options::default()` they are the defaults
/// ([`carry_composition`] names them). [`Solution::composition`] reports what ran.
///
/// Honours [`Options::presolve`] and [`Options::scale`]: when set (the default) the presolved model
/// is scaled through [`solve_scaled`] with the residual-gated [`GeometricMean`] before the inner
/// solve — the same composition the CLI runs, so the library `solve` is the shipped default. The
/// scaler declines (identity, no clone, byte-identical path) wherever scaling would not deliver a
/// well-conditioned matrix; when it fires, [`Solution::scaling_applied`] says so.
// Runs the built-in simplex with the components the run-time selectors on `opts` name: the dual
// pricer (`edge_weight`), the dual ratio test (`dual.ratio.*`) and dual phase 1 (`dual_phase1`)
// are resolved once, before the first pivot, and under `Options::default()` they are the carry's
// own ([`carry_composition`] names them). [`Solution::composition`] reports what ran.
//
// Honours [`Options::presolve`] and [`Options::scale`]: when set (the carry default) the presolved
// model is scaled through [`solve_scaled`] with the residual-gated [`GeometricMean`] before the
// inner solve — the same composition the CLI runs, so the library `solve` *is* the shipped carry.
// The scaler declines (identity, no clone, byte-identical path) wherever scaling would not deliver
// a well-conditioned matrix; when it fires, [`Solution::scaling_applied`] says so.
#[must_use]
pub fn solve(lp: &Model, opts: &Options) -> Solution {
    solve_pipeline(lp, opts, |model, use_opts| {
        solve_with_basis(model, use_opts, SparseLu::new(model.num_rows()))
    })
}

/// The pipeline [`solve`] runs — the node-shape route, presolve and scaling per `opts`, around an
/// `inner` solve of the model the pipeline hands it.
pub(crate) fn solve_pipeline(
    lp: &Model,
    opts: &Options,
    inner: impl Fn(&Model, &Options) -> Solution,
) -> Solution {
    let enabled = match opts.presolve {
        PresolveMode::Off => false,
        PresolveMode::On => true,
        PresolveMode::Auto => lp.num_rows() >= PRESOLVE_AUTO_ROWS_THRESHOLD,
    };
    // increment 2: the node-shape method selector (default-off). When armed, decide the route
    // on the **ORIGINAL** model — its network character is what predicts the crash win, and presolve
    // reshapes the matrix (e.g. collapses ic97's 2-entry columns), so a post-presolve scan
    // mispredicts. The crash still runs on the reduced model; only the *decision* reads the raw
    // structure. A network-like model routes to primal + start-crash, everything else to the dual
    // carry — a pure routing choice (same optimum either way), stamped on the Solution. Off, this is
    // byte-identical to the pre-inc2 dispatch (`route` is `None`, `use_opts` is `opts`).
    let route = opts.method_by_shape.then(|| node_shape_route(lp));
    let routed; // owns the primal+crash opts on the crash route; lives as long as `use_opts`
    let use_opts = match route {
        Some(NodeShapeRoute::Crash) => {
            routed = Options {
                driver: Driver::Primal,
                start_crash: true,
                ..opts.clone()
            };
            &routed
        }
        _ => opts,
    };
    let presolver = DefaultPresolve::shipped();
    // the reduced model is scaled, so presolve and scaling both run — the CLI's composition, now
    // the library's too.
    let run = |model: &Model| {
        solve_scaled_checked(model, use_opts.scale, use_opts.optimality_tol, |m| {
            inner(m, use_opts)
        })
    };
    // The dualizer sits inside presolve and outside scaling: the dual form is built from the
    // reduced primal, and the inner solve scales whichever form it is handed. The dualize route
    // decides here too, from the presolved model's dimensions — the coordinates its corpus was
    // measured in — unless an explicit `dualize` pin already decided.
    let mut sol = presolve_then(lp, &presolver, enabled, |model| {
        let routed = (!use_opts.dualize && use_opts.adaptive_dualize_enabled()).then(|| {
            crate::lp::adaptive::instance::dualize(&crate::lp::adaptive::instance::ModelDims::of(
                model,
            ))
        });
        let to_dual = use_opts.dualize
            || matches!(
                routed,
                Some(crate::lp::adaptive::instance::DualizeRoute::Dual)
            );
        let mut sol = if to_dual {
            solve_dual_form(model, use_opts, run)
        } else {
            run(model)
        };
        sol.adaptive_dualize = routed;
        sol
    });
    if let Some(r) = route {
        sol.node_shape_route = r;
    }
    sol
}

/// Solves `model` through `inner`, scaled by the gated geometric-mean scaler when `scale` is set,
/// and checks an optimum reached unscaled.
///
/// An unscaled solve (scaling off, or the scaler's gate declined) judges each row's dual at the
/// absolute tolerance, and a row of large entries carries a dual too small to read there, so a
/// vertex can read optimal and not be. Such an optimum is read once more in the row-scaled space
/// ([`row_scaled_dual_violations`]); when it fails there, the model is solved again with the
/// scaling applied regardless of the gate, where the reading is honest, and that solution is
/// returned with [`Solution::rescaled_after_row_check`] set.
pub(crate) fn solve_scaled_checked<F: Fn(&Model) -> Solution>(
    model: &Model,
    scale: bool,
    optimality_tol: f64,
    inner: F,
) -> Solution {
    let sol = if scale {
        solve_scaled(model, &GeometricMean::default(), &inner)
    } else {
        inner(model)
    };
    if sol.scaling_applied
        || sol.status != Status::Optimal
        || row_scaled_dual_violations(model, &sol, optimality_tol) == 0
    {
        return sol;
    }
    let mut rescued = solve_scaled(model, &GeometricMean::ungated(), &inner);
    rescued.rescaled_after_row_check = true;
    rescued
}

/// How many logicals of `sol`'s final basis are dual-infeasible once their row is scaled: the
/// reduced cost of row `i`'s logical is its row dual `y_i`, and in a space where the row is divided
/// by `g_i = √(max|a_ij|·min|a_ij|)` that dual reads `y_i · g_i`. A violation is a nonbasic logical
/// whose scaled dual has the wrong sign by more than `opt`. Rows with `g_i ≤ 1` read as they do
/// unscaled, and the solve already judged them; they are skipped.
fn row_scaled_dual_violations(model: &Model, sol: &Solution, opt: f64) -> usize {
    let (n, m) = (model.num_cols(), model.num_rows());
    if sol.row_duals.len() != m || sol.var_status.len() != n + m {
        return 0;
    }
    let sense_sign = match model.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let mut row_max = vec![0.0f64; m];
    let mut row_min = vec![f64::INFINITY; m];
    for j in 0..n {
        for k in model.col_ptr[j]..model.col_ptr[j + 1] {
            let a = model.val[k].abs();
            if a > 0.0 {
                let i = model.row_idx[k];
                row_max[i] = row_max[i].max(a);
                row_min[i] = row_min[i].min(a);
            }
        }
    }
    (0..m)
        .filter(|&i| {
            let g = (row_max[i] * row_min[i]).sqrt();
            if g <= 1.0 || g.is_nan() || model.row_lower[i] == model.row_upper[i] {
                return false;
            }
            // `row_duals` are in the model's sense; the solver's own minimizing duals are their
            // negation on a maximization model.
            let d = sense_sign * sol.row_duals[i] * g;
            match sol.var_status[n + i] {
                BasisStatus::Basic => false,
                BasisStatus::NonbasicLower => d < -opt,
                BasisStatus::NonbasicUpper => d > opt,
                BasisStatus::NonbasicFree => d.abs() > opt,
            }
        })
        .count()
}

/// **node-shape detector.** Classify `lp` as **network-like** (route to the primal +
/// start-construction crash) or not (route to the default dual) from a cheap structural scan. One
/// O(nnz) pass over the CSC matrix: the **2-entry-column share** (network-edge fraction) and the
/// **max constraint-row degree**. Network-like ⟺ share ≥ `NODE_SHAPE_MIN_2ENTRY_SHARE` (0.70)
/// **and** every row degree ≤ `NODE_SHAPE_MAX_ROW_DEGREE` (10).
///
/// Both clauses are needed: high 2-entry share is the network-edge signal (necessary — a
/// spanning-forest crash needs forest-edge columns), but it is **not sufficient** — a random matrix
/// can be network-like by share alone yet a large crash *loss*, distinguished only by one dense
/// coupling row. Network-like node roots route to the crash and **everything else** to the default
/// dual. Returns [`NodeShapeRoute::Carry`] or [`NodeShapeRoute::Crash`] (never `Off`); a caller
/// stamps `Off` when the selector is disarmed.
// **increment-2 node-shape detector.** Classify `lp` as **network-like** (route to the primal +
// start-construction crash) or not (route to the dual carry) from a cheap structural scan — the
// static shape selector of the node-shape method race.
// One O(nnz) pass over the CSC matrix: the **2-entry-column share** (network-edge fraction) and the
// **max constraint-row degree**. Network-like ⟺ share ≥ `NODE_SHAPE_MIN_2ENTRY_SHARE` (0.70) **and**
// every row degree ≤ `NODE_SHAPE_MAX_ROW_DEGREE` (10).
// Both clauses are load-bearing (the predictor validation): high 2-entry share is the
// network-edge signal (necessary — a spanning-forest crash needs forest-edge columns), but it is **not
// sufficient** — a random matrix (`rmatr100-p10`, share 0.97) is network-like by share alone yet a 28×
// crash *loss*, distinguished only by its one dense coupling row (max degree 100 vs every winner ≤ 6).
// Validated to route the network-like node roots to the crash and **everything else** — the
// Sprint/Cruise cross-section, the non-network node LPs, the crash-hostile shapes (including the wedge
// instances) — to the carry, with zero false positives. Returns [`NodeShapeRoute::Carry`] or
// [`NodeShapeRoute::Crash`] (never `Off`); a caller stamps `Off` when the selector is disarmed.
#[must_use]
pub fn node_shape_route(lp: &Model) -> NodeShapeRoute {
    let (share, max_deg) = node_shape_metrics(lp);
    if share >= NODE_SHAPE_MIN_2ENTRY_SHARE && max_deg <= NODE_SHAPE_MAX_ROW_DEGREE {
        NodeShapeRoute::Crash
    } else {
        NodeShapeRoute::Carry
    }
}

/// **increment-2 node-shape metrics** — the two structural signals [`node_shape_route`]
/// thresholds: the **2-entry-column share** (network-edge fraction over non-empty structural columns)
/// and the **max constraint-row degree**. One O(nnz) pass over the CSC matrix. Exposed so a benchmark
/// / diagnostic (the CLI `--stats`) can read what the detector saw on the *post-presolve* model — the
/// model the crash actually operates on, whose structure differs from the raw MPS. `(0.0, 0)` for an
/// empty model.
#[must_use]
pub fn node_shape_metrics(lp: &Model) -> (f64, u32) {
    let n = lp.num_cols();
    let m = lp.num_rows();
    if n == 0 || m == 0 {
        return (0.0, 0);
    }
    let mut two_entry = 0usize;
    let mut nonempty = 0usize;
    let mut row_deg = vec![0u32; m];
    for j in 0..n {
        let nnz = lp.col_ptr[j + 1] - lp.col_ptr[j];
        if nnz > 0 {
            nonempty += 1;
        }
        if nnz == 2 {
            two_entry += 1;
        }
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            row_deg[lp.row_idx[k]] += 1;
        }
    }
    if nonempty == 0 {
        return (0.0, 0);
    }
    #[allow(clippy::cast_precision_loss)] // counts are far below f64's exact-integer range
    let share = two_entry as f64 / nonempty as f64;
    let max_deg = row_deg.iter().copied().max().unwrap_or(0);
    (share, max_deg)
}

/// Wrap a `solve_fn` with explicit presolve. When `enabled`, run [`DefaultPresolve`], solve the
/// reduced model, and lift the reduced primal back to the original space via the reduction log so the
/// returned [`Solution`] is always in original coordinates and its objective is re-reported on the
/// original model. When presolve *proves* infeasibility it returns [`Status::Infeasible`] with no
/// solve. When disabled, the original model is solved untouched.
///
/// `solve_fn` MUST size its own basis from the [`Model`] it is handed (the reduced model has fewer rows
/// than the original) — e.g. `|m| solve_with_basis(m, opts, SparseLu::new(m.num_rows()))`. This is the
/// choke point that keeps the solver presolve-agnostic; it only ever sees the model it is given.
#[must_use]
pub fn solve_with_presolve<F: Fn(&Model) -> Solution>(
    lp: &Model,
    enabled: bool,
    solve_fn: F,
) -> Solution {
    presolve_then(lp, &DefaultPresolve::shipped(), enabled, solve_fn)
}

/// [`solve_with_presolve`] over an explicit [`Presolver`] — the one presolve choke point, shared by
/// the shipped-presolver wrapper above and [`solve`]'s pipeline.
fn presolve_then<F: Fn(&Model) -> Solution>(
    lp: &Model,
    presolver: &impl Presolver,
    enabled: bool,
    solve_fn: F,
) -> Solution {
    if !enabled {
        return solve_fn(lp);
    }
    let result = presolver.presolve(lp);
    match result.status {
        // Presolve proved infeasibility structurally — no solve needed.
        PresolveStatus::Infeasible => Solution::structurally_infeasible(),
        PresolveStatus::Reduced => {
            let mut sol = solve_fn(&result.model);
            // Lift the reduced primal to original coordinates and re-report the objective on the
            // ORIGINAL model (the reduced model dropped columns and carries an objective offset).
            if sol.status == Status::Optimal {
                let x = result.reductions.postsolve(&sol.x);
                let dot: f64 = lp.obj.iter().zip(&x).map(|(&c, &xj)| c * xj).sum();
                sol.objective = dot + lp.obj_offset;
                sol.x = x;
            }
            sol
        }
    }
}

/// The composition the **shipped default** names: the seven per-pivot components
/// `Options::default()` is meant to run, written down here rather than resolved from the defaults.
/// Compare it against [`Solution::composition`], which the solve fills in from the components that
/// actually ran.
///
/// This is the second half of the default-configuration guardrail, and the two halves catch
/// different mistakes: the `carry_identity_is_pinned` golden pins the default [`Options`]
/// **values** (a moved tolerance, a flipped bool), while this pins the default **component
/// identity** (a pricer, ratio test, or phase-1 rule quietly swapped). Either can move without the
/// other noticing — the `EdgeWeightMode` selector and the component it resolves to are different
/// things — so both are pinned.
///
/// Changing the default is allowed; it just cannot happen *silently*. A change that moves the
/// default updates this name in the same PR.
// The composition the **shipped carry** names: the seven per-pivot components `Options::default()`
// is meant to run, written down here rather than resolved from the defaults. Compare it against
// [`Solution::composition`], which the solve fills in from the components that actually ran.
// This is the second half of the carry guardrail, and the two halves catch different mistakes:
// the `carry_identity_is_pinned` golden pins the default [`Options`] **values** (a moved
// tolerance, a flipped bool), while this pins the default **component identity** (a pricer, ratio
// test, or phase-1 rule quietly swapped). Either can move without the other noticing — the
// `EdgeWeightMode` selector and the component it resolves to are different things — so both are
// pinned.
//
// Changing the carry is of course allowed; it just cannot happen *silently*. A deliberate promotion
// updates this name in the same PR as the default it promotes, exactly as a lever promotion
// re-captures the fingerprint.
#[must_use]
pub fn carry_composition() -> &'static str {
    static CARRY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    CARRY.get_or_init(|| {
        use std::any::type_name;
        let primal = [
            type_name::<SparseLu>(),
            type_name::<Devex>(),
            type_name::<Harris>(),
            type_name::<Serial>(),
        ];
        composition_name(primal, &DualCaps::carry())
    })
}

/// The name of a composition: the basis, primal pricing, primal ratio test and orchestrator
/// components' names and the three dual components', rendered `(a, b, …)` — the way `type_name`
/// renders a tuple, so a built-in composition reads exactly as its seven-tuple of types.
fn composition_name(primal: [&str; 4], dual: &DualCaps) -> String {
    let [basis, pricing, ratio, orchestrator] = primal;
    let [pricer, dual_ratio, phase1] = &dual.names;
    format!("({basis}, {pricing}, {ratio}, {orchestrator}, {pricer}, {dual_ratio}, {phase1})")
}

/// The dual ratio strategy, resolved from its two runtime selectors — the value [`DualCaps::resolve`]
/// reads for every entry, cold and warm, so they cannot resolve the same `Options` to different
/// ratio tests.
///
/// The axis is three-valued — textbook, BFRT, and BFRT+screen. `bound_flip = false` is the
/// textbook test whatever the screen flag says: the screen is a BFRT candidate filter and has no
/// textbook counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RatioPick {
    Textbook,
    Bfrt,
    BfrtScreened,
}

impl DualRatioConfig {
    /// Resolve the ratio strategy this configuration names — see [`RatioPick`].
    #[inline]
    pub(crate) fn pick(&self) -> RatioPick {
        match (self.bound_flip, self.movability_screen) {
            (false, _) => RatioPick::Textbook,
            (true, false) => RatioPick::Bfrt,
            (true, true) => RatioPick::BfrtScreened,
        }
    }
}

/// **The dual entry.** Route the instance (the adaptive units that amend `opts` or hint the basis),
/// resolve the dual strategies from the routed `opts` — once, before the first pivot — and run the
/// solver. Every cold entry funnels through here, so the components a solve runs are always the
/// ones its routed `Options` name. The warm-start entry [`reoptimize`] resolves through the same
/// [`DualCaps::resolve`].
fn run_dual(
    lp: &Model,
    opts: &Options,
    basis: Box<dyn Basis + Send>,
    pricing: Box<dyn Pricing + Send>,
    ratio: Box<dyn RatioTest + Send>,
    orchestrator: Box<dyn SolveOrchestrator + Send>,
) -> Solution {
    let started = std::time::Instant::now();
    let routing = route_instance(lp, opts, &*basis);
    let opts = routing.opts.as_ref().unwrap_or(opts);
    let mut sol = construct_and_run(
        lp,
        opts,
        basis,
        pricing,
        ratio,
        orchestrator,
        DualCaps::resolve(opts),
    );
    if sol.phase1_dual_handoff {
        sol = dual_after_primal_phase1(lp, opts, sol, started.elapsed().as_secs_f64());
    }
    routing.stamp(&mut sol);
    sol
}

/// A primal-driver solve whose phase 1 ended on an infeasible point with no ray that proves it
/// (`Solution::phase1_dual_handoff`): the dual driver decides the model instead, as it proves
/// infeasibility with a ray it verifies or reaches the optimum, the way the dual hands its own
/// cleanup to the primal. It runs cold, on the factorization and orchestrator `solve_with_basis`
/// builds (the primal-side pricing and ratio test are the primal loop's and the dual reads
/// neither), under what is left of the iteration cap and the time limit (`spent` seconds are
/// gone). The primal's pivots count in the result. Its state is not shared: the solver allocates
/// the dual driver's state only for a dual solve.
fn dual_after_primal_phase1(lp: &Model, opts: &Options, primal: Solution, spent: f64) -> Solution {
    let time_limit = match opts.time_limit {
        Some(t) if t <= spent => return primal,
        Some(t) => Some(t - spent),
        None => None,
    };
    if primal.iters >= opts.max_iters {
        return primal;
    }
    let dual_opts = Options {
        driver: Driver::Dual,
        max_iters: opts.max_iters - primal.iters,
        time_limit,
        ..opts.clone()
    };
    let mut sol = construct_and_run(
        lp,
        &dual_opts,
        Box::new(SparseLu::new(lp.num_rows())),
        dual_opts.primal_pricing(),
        dual_opts.primal_ratio(),
        Box::new(Serial),
        DualCaps::resolve(&dual_opts),
    );
    sol.iters += primal.iters;
    sol.phase1_dual_handoff = true;
    sol
}

/// Construct the [`Solver`] and run it — the one place the components meet the solver.
///
/// setup attribution (feature `iter-profile`): time the `[A|−I]` form build + solver
/// construction separately from the run, so a cold-solve setup cost splits into form-build vs
/// first-factorize vs rest (the driver prints the factorize half). Prints once per solve;
/// compiles out of a default release build.
#[inline]
fn construct_and_run<'a>(
    lp: &'a Model,
    opts: &'a Options,
    basis: Box<dyn Basis + Send>,
    pricing: Box<dyn Pricing + Send>,
    ratio: Box<dyn RatioTest + Send>,
    orchestrator: Box<dyn SolveOrchestrator + Send>,
    dual: DualStrategies,
) -> Solution {
    #[cfg(feature = "iter-profile")]
    let sp_construct = std::time::Instant::now();
    let s = Solver::new(lp, opts, basis, pricing, ratio, orchestrator, dual);
    #[cfg(feature = "iter-profile")]
    eprintln!(
        "setup-profile: construct_nanos={}",
        sp_construct.elapsed().as_nanos()
    );
    s.run()
}

/// What the instance-adaptive routing decided for one solve: the amended `Options` copy (only when
/// a unit that decides an `Options` member fired — the default path never clones) and the per-unit
/// routes to stamp on the [`Solution`].
// What the instance-adaptive routing decided for one solve: the amended `Options` copy (only when
// a unit that decides an `Options` member fired — the carry path never clones) and the per-unit
// routes to stamp on the [`Solution`].
struct InstanceRouting {
    opts: Option<Options>,
    dse_batch: Option<bool>,
    refactor_clock: Option<crate::lp::adaptive::instance::RefactorClockRoute>,
    slipstream: Option<bool>,
    compound: Option<crate::lp::adaptive::instance::CompoundRoute>,
    ft_chain: Option<crate::lp::adaptive::instance::FtChainRoute>,
}

impl InstanceRouting {
    /// Record what routed on the solution, so every run says plainly what it chose.
    fn stamp(&self, sol: &mut Solution) {
        sol.adaptive_dse_batch = self.dse_batch;
        sol.adaptive_refactor_clock = self.refactor_clock;
        sol.slipstream_by_size = self.slipstream;
        sol.adaptive_compound = self.compound;
        sol.adaptive_ft_chain = self.ft_chain;
    }
}

/// The instance-adaptive routing every composition funnels through, decided BEFORE the solve.
/// Features are the solve-time model dimensions — the model this entry was handed, the same model
/// whose basis the routed kernel factors. The resolver decides whether each route is armed at all
/// (a pin on the routed knob > the unit's own flag > the compiled default); with nothing armed this
/// costs a handful of bool tests and the default path is byte-identical. The warm-start
/// `reoptimize` path does NOT route.
///
/// Every armed unit reads the same solve-time dimensions, so the `O(nnz + n log n)` derivation
/// happens once; with no unit armed it does not happen at all.
// The instance-adaptive routing every composition funnels through, decided BEFORE the solve.
// Features are the solve-time model dimensions — the model this entry was handed, the same model
// whose basis the routed kernel factors. The resolver decides whether each route is armed at all
// (a pin on the routed knob > the unit's own flag > the compiled default); with nothing armed this
// costs a handful of bool tests and the carry is byte-identical. The warm-start `reoptimize` path
// does NOT route (the MILP tiny-reopt question is measured separately).
fn route_instance(lp: &Model, opts: &Options, basis: &dyn Basis) -> InstanceRouting {
    let compound_armed = opts.adaptive_compound_enabled();
    let dims = (opts.adaptive_dse_batch_enabled()
        || opts.adaptive_refactor_clock_enabled()
        || opts.slipstream_by_size
        || compound_armed
        || opts.adaptive_ft_chain_enabled())
    .then(|| crate::lp::adaptive::instance::ModelDims::of(lp));
    // the DSE-recompute route: a hint on the basis, a no-op on basis impls without the batched
    // kernel.
    let predicted = if let Some(dims) = dims.as_ref().filter(|_| opts.adaptive_dse_batch_enabled())
    {
        let choice = crate::lp::adaptive::instance::dse_batch(dims);
        basis.set_dse_recompute_batched_hint(choice);
        Some(choice)
    } else {
        None
    };
    // the same seam for the synthetic refactorize clock's α.
    let predicted_clock = if let Some(dims) = dims
        .as_ref()
        .filter(|_| opts.adaptive_refactor_clock_enabled())
    {
        let route = crate::lp::adaptive::instance::refactor_clock(dims);
        basis.set_refactor_clock_hint(route.alpha());
        Some(route)
    } else {
        None
    };
    // increment 6: the same seam for the slipstream configuration's size route. Unlike the
    // two units above, this one is not a basis hint — it decides two `Options` members, so the
    // decision has to reach the composition through `opts`. A routed solve therefore runs against
    // an amended *copy*; the carry path never clones, and a routed-OUT copy is field-identical to
    // the carry because both members' compiled defaults are `false`.
    let slipstream_by_size = opts.slipstream_by_size.then(|| {
        crate::lp::adaptive::instance::slipstream(dims.as_ref().expect("armed ⇒ derived"))
    });
    let mut routed = slipstream_by_size.map(|engage| {
        let mut routed = opts.clone();
        routed.slipstream_candidate_set = engage;
        routed.slipstream_sparse_basic_update = engage;
        routed
    });
    // `compound`: the dual pricer, chosen once before the solve and used for all of it. Like the
    // slipstream route this decides an `Options` member rather than a basis hint, so it amends the
    // **same** copy: whichever route fires first creates it and the other adds to it. Two
    // independent clones of `opts` would each carry only their own amendment, and the second to be
    // handed to `Solver::new` would silently discard the first — so there is exactly one amended
    // copy, created lazily. With neither route armed nothing is cloned at all and the carry path is
    // byte-identical. The choice is deliberately taken once and never revisited — a
    // reference-framework pricer cannot be entered mid-solve, which is the whole reason this route
    // sits here at the entry and not beside the pricing loop.
    let predicted_compound = if let Some(dims) = dims.as_ref().filter(|_| compound_armed) {
        let route = crate::lp::adaptive::instance::compound(dims);
        routed.get_or_insert_with(|| opts.clone()).edge_weight = route.edge_weight();
        Some(route)
    } else {
        None
    };
    // the FT-chain route: the clock half is a basis hint (applied after the clock route's, so
    // armed together this is the α that lands), the scheme half is an `Options` member and goes
    // through the amended copy exactly as the slipstream route's do. A `Carry` route amends
    // nothing and hints the compiled default, so it is the shipped pair, not a copy of it.
    if opts.rebuild_on_drift {
        // the drift-triggered rebuild decides the chain's end; the count budget is a memory guard.
        basis.set_eta_budget_hint(Some(ETA_CHAIN_GUARD));
    }
    if let Some(rho) = opts.rebuild_work_clock {
        // the work clock decides the chain's end; the count budget is a memory guard.
        basis.set_work_clock_hint(Some(rho));
        basis.set_eta_budget_hint(Some(ETA_CHAIN_GUARD));
    }
    if opts.rebuild_amortized_clock {
        // the amortized clock runs a chain past the count budget while the rebuild would not pay.
        basis.set_amortized_clock_hint(true);
    }
    let predicted_chain =
        if let Some(dims) = dims.as_ref().filter(|_| opts.adaptive_ft_chain_enabled()) {
            let route = crate::lp::adaptive::instance::ft_chain(dims);
            basis.set_refactor_clock_hint(route.alpha());
            if route.append() {
                routed.get_or_insert_with(|| opts.clone()).ft_scheme_append = true;
            }
            Some(route)
        } else {
            None
        };
    InstanceRouting {
        opts: routed,
        dse_batch: predicted,
        refactor_clock: predicted_clock,
        slipstream: slipstream_by_size,
        compound: predicted_compound,
        ft_chain: predicted_chain,
    }
}

/// Solve `lp` with an explicit [`Basis`] factorization (default [`Devex`] pricing, the ratio test
/// [`Options::primal_ratio_test`] names, **no presolve, no scaling**). The factorization is rebuilt from the starting basis
/// before the first solve, so it may be passed in fresh. Used to cross-check basis implementations
/// against the same pricing.
///
/// `solve_with_basis`, [`solve_with_pricing`] and [`solve_with_ratio_test`] are the **value ladder**: the
/// primal-side strategies are passed as constructed values, positionally, and the dual-side strategies come
/// from the runtime selectors on `opts`, exactly as [`solve`] resolves them. They run the model they
/// are handed, raw.
#[must_use]
pub fn solve_with_basis<B: Basis + Send + 'static>(
    lp: &Model,
    opts: &Options,
    basis: B,
) -> Solution {
    run_dual(
        lp,
        opts,
        Box::new(basis),
        opts.primal_pricing(),
        opts.primal_ratio(),
        Box::new(Serial),
    )
}

/// Solve `lp` with an explicit matrix [`Scaler`] (ADR 0002 (Pluggable strategies)), default [`SparseLu`] /[`Devex`] /
/// the ratio test [`Options::primal_ratio_test`] names. The scaler is applied once before the first factorization and the primal solution
/// is **unscaled** on return (the objective is already in original units — see [`crate::lp::scaling`]).
/// The default [`solve`] already scales with [`GeometricMean`] when [`Options::scale`] is set (the
/// default); this entry is for choosing a different scaler explicitly.
///
/// [`GeometricMean`] is iterated geometric-mean scaling, the fix for severely ill-conditioned
/// instances where a relative feasibility tolerance alone is not enough to certify a feasible
/// point.
#[must_use]
pub fn solve_with_scaler<S: Scaler>(lp: &Model, opts: &Options, scaler: &S) -> Solution {
    let basis_rows = lp.num_rows();
    solve_scaled(lp, scaler, |scaled| {
        run_dual(
            scaled,
            opts,
            Box::new(SparseLu::new(basis_rows)),
            opts.primal_pricing(),
            opts.primal_ratio(),
            Box::new(Serial),
        )
    })
}

/// Apply a [`Scaler`] to `lp`, solve the scaled problem with `solve_fn`, and **unscale** the primal
/// solution before returning it (the objective is already in original units — see
/// [`crate::lp::scaling`]). When the scaler declines (an identity scaling — an already-balanced matrix,
/// or the improvement gate rejecting), the original `lp` is solved with no clone and no unscale, so
/// the well-scaled common case pays nothing.
///
/// This is the single choke point where scaling enters the solve, keeping the solver itself
/// scaling-agnostic (it only ever sees a better-conditioned `Model`). Public so a caller composing its
/// own basis/pricer/presolve (e.g. the CLI's `lp.simplex.scaling.enabled` path) can scale the model it hands the
/// inner solve without going through [`solve_with_scaler`]'s fixed `SparseLu`/`Devex` choice.
#[must_use]
pub fn solve_scaled<S: Scaler, F: FnOnce(&Model) -> Solution>(
    lp: &Model,
    scaler: &S,
    solve_fn: F,
) -> Solution {
    let scaling = scaler.compute(lp);
    if scaling.is_identity() {
        return solve_fn(lp);
    }
    let scaled = scaling.apply(lp);
    let mut sol = solve_fn(&scaled);
    if !sol.x.is_empty() {
        scaling.unscale_x(&mut sol.x);
    }
    if !sol.row_duals.is_empty() {
        scaling.unscale_y(&mut sol.row_duals);
    }
    sol.scaling_applied = true;
    sol
}

/// Solve `lp` with an explicit [`Basis`] factorization **and** [`Pricing`] rule (the ratio test
/// [`Options::primal_ratio_test`] names, **no scaling**). Both may be passed in fresh.
#[must_use]
pub fn solve_with_pricing<B: Basis + Send + 'static, P: Pricing + Send + 'static>(
    lp: &Model,
    opts: &Options,
    basis: B,
    pricing: P,
) -> Solution {
    run_dual(
        lp,
        opts,
        Box::new(basis),
        Box::new(pricing),
        opts.primal_ratio(),
        Box::new(Serial),
    )
}

/// Solve `lp` with an explicit [`Basis`], [`Pricing`], **and** [`RatioTest`] rule — full control
/// over all three pluggable strategies (ADR 0002 (Pluggable strategies)), **no scaling**. All may be passed in fresh. Used
/// to cross-check ratio-test rules against the same pricing and factorization.
#[must_use]
pub fn solve_with_ratio_test<
    B: Basis + Send + 'static,
    P: Pricing + Send + 'static,
    R: RatioTest + Send + 'static,
>(
    lp: &Model,
    opts: &Options,
    basis: B,
    pricing: P,
    ratio: R,
) -> Solution {
    run_dual(
        lp,
        opts,
        Box::new(basis),
        Box::new(pricing),
        Box::new(ratio),
        Box::new(Serial),
    )
}

/// **visited-basis taboo — per-column hash.** Mixes a basic column index into a 64-bit value
/// with the SplitMix64 finalizer (a well-distributed integer bijection). The dual loop XORs these to
/// form an **order-independent** hash of the basic column *set*: XOR is commutative and associative
/// (set membership, not row order, is what a revisited basis shares) and self-inverse (so a pivot
/// removes the leaving column and adds the entering one in a single `^=`). A good mix is essential —
/// the raw column indices are small consecutive integers, so XORing them directly would collide
/// constantly (e.g. `{1,2}` and `{0,3}` both XOR to `3`); SplitMix64 scatters them across the whole
/// word so distinct sets collide only at the ~`2⁻⁶⁴` birthday rate. A hash collision is *safe*
/// regardless: it can only taboo a row that was not truly cycling, costing one extra refactorize, never
/// a wrong answer (the taboo is a transient selection mask, and CHUZR still requires a genuinely
/// infeasible row).
#[inline]
fn column_hash(col: usize) -> u64 {
    // SplitMix64 finalizer.
    let mut z = (col as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Validate a **Farkas / dual-infeasibility ray** `y` against `lp`: does it actually *prove*
/// the primal is infeasible? Returns `true` iff `y` certifies infeasibility of `{A x = s,
/// l ≤ x ≤ u, rl ≤ s ≤ ru}` (Farkas' lemma). This is the observable oracle the validation gate's
/// Gate 3 asserts against [`Solution::farkas_ray`].
///
/// **The certificate.** Project the ray onto the columns, `z_j = (Aᵀy)_j`. Any feasible point
/// satisfies `z·x = yᵀ(A x) = yᵀs`, so the scalar `yᵀs` is pinned to `z·x`. But each side is
/// independently *bounded by its box*: `z·x` ranges over `[Σ minⱼ, Σ maxⱼ]` of `z_j·x_j` across the
/// column boxes, and `yᵀs` over the row boxes. If those two reachable intervals are **disjoint**,
/// no point can satisfy `z·x = yᵀs` — the system is infeasible, and `y` is a valid certificate. This
/// box-interval test is sign-convention-free and exact (it never needs the dual's internal pivot
/// signs), so it is a sound oracle for *any* valid ray, however the driver produced it.
///
/// **Numerics of the certificate** (the same approach HiGHS takes to its primal-infeasibility
/// proof, plus the fix for the false `Infeasible` pilot87 declared under a perturbed or
/// re-associated path):
///
/// - A ray entry `y_i` is dropped only when its **contribution** is negligible — `|y_i| · max_k
///   |A_ik| ≤ FARKAS_SMALL_VALUE`, the same row-scaled test HiGHS applies to its own pivotal-row
///   dual ray, never by an absolute bar on `y_i` alone.
/// - A projected coefficient `z_j` that points at an **infinite** bound is not silently ignored:
///   its magnitude is accumulated (`sum_inf`) and once that sum exceeds FARKAS_SMALL_VALUE the
///   reachable interval is genuinely unbounded on that side and **no proof exists**. The former
///   absolute drop of every `|z_j| ≤ feas_tol` erased exactly these terms — on a badly scaled model
///   whose ray comes through an ill-conditioned basis, hundreds of `z_j ∈ (1e-9, 1e-7)` on
///   one-sided columns were dropped and a bounded "interval" was manufactured (pilot87 →
///   `Infeasible` after 3975 pivots under `lp.simplex.method.dual.perturbation.on_boundflip_phase1`; a feasible LP).
/// - Every sum — `z = Aᵀy`, the two interval ends — is **compensated** (Neumaier), the f64
///   analogue of the compensated-arithmetic type HiGHS uses for the same `Aᵀy` product: the gap
///   test is absolute in
///   `feas_tol`, so the accumulation error must sit well below it.
///
/// The crate-private `farkas_ray_certifies` threads its own bounds; both are `false` for a ray of
/// the wrong length.
#[must_use]
pub fn farkas_ray_is_valid(lp: &Model, y: &[f64], feas_tol: f64) -> bool {
    farkas_ray_certifies(
        lp,
        y,
        feas_tol,
        &lp.col_lower,
        &lp.col_upper,
        &lp.row_lower,
        &lp.row_upper,
    )
}

/// **The certificate's small-value bar** — the same noise floor HiGHS holds its own ray entries
/// to (1e-9): a ray entry whose
/// contribution `|y_i| · max|A_i·|` is below it is noise and is dropped; the accumulated magnitude
/// of projected coefficients pointing at infinite bounds must stay below it for the reachable
/// interval to count as bounded. **Provisional**: HiGHS's constant, adopted unfitted — it is a
/// noise floor, not a tuning knob.
const FARKAS_SMALL_VALUE: f64 = 1e-9;

/// The core of [`farkas_ray_is_valid`] against **explicitly supplied** variable/row boxes instead of
/// `lp`'s own bounds. The matrix `A` still comes from `lp` — branching only tightens bounds, never
/// touches `A` — but the boxes are threaded in so a **warm-started node solve** can certify
/// infeasibility against its *node* bounds. On the warm path the tightened `(col, lo, hi)` overrides
/// live in the solver's working arrays (`self.core.lo`/`self.core.hi`), while `self.core.lp` is the immutable,
/// shared **root** model; validating the ray against the root's looser bounds would fail to certify a
/// node made infeasible purely by branching, wrongly stalling the dual into `IterationLimit`. For a
/// cold solve the caller passes `lp`'s own bounds (`self.core.lo[..n] == lp.col_lower`, etc. — see
/// `Solver::new`), so this is bit-identical to the pre-behavior.
#[must_use]
pub(crate) fn farkas_ray_certifies(
    lp: &Model,
    y: &[f64],
    feas_tol: f64,
    col_lower: &[f64],
    col_upper: &[f64],
    row_lower: &[f64],
    row_upper: &[f64],
) -> bool {
    let n = lp.num_cols();
    let m = lp.num_rows();
    if y.len() != m {
        return false;
    }
    // Row-side refinement (the same row-scaled zeroing HiGHS applies to its own pivotal-row dual
    // ray): an entry whose product
    // with the largest coefficient in its row is below the small-value bar cannot move the proof
    // and only adds noise to `z`. Refined ONCE, and both sides read the refined ray — a term
    // dropped from `yᵀs` is dropped from `Aᵀy` too, so the certificate stays an identity of one
    // vector.
    let mut row_max = vec![0.0f64; m];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            let a = lp.val[k].abs();
            if a > row_max[i] {
                row_max[i] = a;
            }
        }
    }
    let y_ref: Vec<f64> = y
        .iter()
        .zip(&row_max)
        .map(|(&yi, &rmax)| {
            if (yi * rmax).abs() <= FARKAS_SMALL_VALUE {
                0.0
            } else {
                yi
            }
        })
        .collect();
    // z_j = (Aᵀ y)_j over the sparse columns of A, compensated.
    let mut z = vec![0.0; n];
    for (j, zj) in z.iter_mut().enumerate() {
        let mut acc = Compensated::default();
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            acc.add(lp.val[k] * y_ref[lp.row_idx[k]]);
        }
        *zj = acc.value();
    }

    // The reachable interval of a linear form `Σ c_i v_i` over the boxes `[lo_i, hi_i]`. A
    // coefficient pointing at an infinite bound makes that end unbounded — unless the coefficient is
    // noise: HiGHS accumulates the magnitude of such coefficients and declares the end infinite once
    // the sum passes the small-value bar, so an ill-conditioned ray's dust on one-sided columns
    // cannot fake a bounded interval, while genuine round-off does not forbid every proof. `None`
    // = unbounded on that end (no proof can use it).
    let interval = |coeffs: &[f64], lo: &[f64], hi: &[f64]| -> (Option<f64>, Option<f64>) {
        let (mut min, mut max) = (Compensated::default(), Compensated::default());
        let (mut inf_min, mut inf_max) = (0.0f64, 0.0f64);
        for (i, &c) in coeffs.iter().enumerate() {
            if c == 0.0 {
                continue;
            }
            // Which bound each end reaches for: c > 0 ⇒ min at lo, max at hi; c < 0 ⇒ the reverse.
            let (min_b, max_b) = if c > 0.0 {
                (lo[i], hi[i])
            } else {
                (hi[i], lo[i])
            };
            if min_b.is_finite() {
                min.add(c * min_b);
            } else {
                inf_min += c.abs();
            }
            if max_b.is_finite() {
                max.add(c * max_b);
            } else {
                inf_max += c.abs();
            }
        }
        (
            (inf_min <= FARKAS_SMALL_VALUE).then(|| min.value()),
            (inf_max <= FARKAS_SMALL_VALUE).then(|| max.value()),
        )
    };

    let (zx_min, zx_max) = interval(&z, col_lower, col_upper);
    let (ys_min, ys_max) = interval(&y_ref, row_lower, row_upper);

    // Disjoint reachable intervals ⇒ `z·x = yᵀs` is unsatisfiable ⇒ the ray proves infeasibility.
    // A strict gap past the feasibility tolerance guards against a touching-but-not-crossing pair;
    // an unbounded end can never be strictly past a finite one.
    let gap_a = matches!((zx_min, ys_max), (Some(a), Some(b)) if a > b + feas_tol);
    let gap_b = matches!((ys_min, zx_max), (Some(a), Some(b)) if a > b + feas_tol);
    gap_a || gap_b
}

/// Which bound a nonbasic variable currently sits at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonbasicAt {
    Lower,
    Upper,
    /// A free variable (both bounds infinite) parked at value 0.
    Zero,
}

impl From<NonbasicAt> for pricing::NonbasicAt {
    fn from(at: NonbasicAt) -> Self {
        match at {
            NonbasicAt::Lower => pricing::NonbasicAt::Lower,
            NonbasicAt::Upper => pricing::NonbasicAt::Upper,
            NonbasicAt::Zero => pricing::NonbasicAt::Zero,
        }
    }
}

impl From<LeaveAt> for NonbasicAt {
    fn from(at: LeaveAt) -> Self {
        // A leaving variable always snaps onto a finite bound it reached, never the free `Zero`
        // state — the ratio test only blocks on finite bounds.
        match at {
            LeaveAt::Lower => NonbasicAt::Lower,
            LeaveAt::Upper => NonbasicAt::Upper,
        }
    }
}

/// Per-variable status in the simplex tableau.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VarStatus {
    Basic,
    Nonbasic(NonbasicAt),
}

/// Bits reserved for the within-column rank in a [`RowView`] scatter key: `key = j << RANK_BITS
/// | rank`. 24 bits bound a single column to 16M nonzeros and leave 40 bits for the column index
/// — both orders of magnitude beyond any LP we load (`u32` indices elsewhere).
const RANK_BITS: u32 = 24;

/// ρ-density switch for the projection: take the scatter path only while `|supp ρ| · DENSITY_DEN ≤
/// m`, else the dense column sweep. Both paths are bit-identical (see [`RowView`]), so this is
/// **pure perf tuning**, not a numerics dial: the scatter does `O(T)` work plus an `O(T log T)`
/// sort (`T` = touched entries), which loses to the branch-predictable dense sweep once ρ's support
/// stops being sparse. `8` (≤ 12.5% support) measured well; revisit with data.
// ρ-density switch for the projection: take the scatter path only while `|supp ρ| · DENSITY_DEN
// ≤ m`, else the dense column sweep. Both paths are bit-identical (see [`RowView`]), so this is
// **pure perf tuning**, not a numerics dial: the scatter does `O(T)` work plus an `O(T log T)`
// sort (`T` = touched entries), which loses to the branch-predictable dense sweep once ρ's
// support stops being sparse — e.g. `25fv47`, whose ρ comes back dense, stays on the sweep.
// `8` (≤ 12.5% support) measured well on the hard tier; revisit with data, not vibes.
const DENSITY_DEN: usize = 8;

/// ρ-density switch for the **accumulate** PRICE path (`Options::price_accumulate`): row-wise while
/// `|supp ρ| / m ≤ PRICE_COL_DENSITY_NUM / PRICE_COL_DENSITY_DEN` (= 0.75), the column sweep above
/// it. Row-wise visits `≈ density(ρ) · nnz(A)` entries against the sweep's `nnz(A)`, so with a
/// per-product cost near the sweep's per-visit cost the crossover sits high — unlike the
/// rank-ordered scatter's `DENSITY_DEN`. **Provisional**: a published constant, adopted as the
/// starting point and not yet fitted.
// ρ-density switch for the **accumulate** PRICE arm (`Options::price_accumulate`): row-wise while
// `|supp ρ| / m ≤ PRICE_COL_DENSITY_NUM / PRICE_COL_DENSITY_DEN` (= 0.75, HiGHS's
// `density_for_column_price_switch`, its PRICE technique choice), the column sweep above it.
// Row-wise visits `≈ density(ρ) · nnz(A)` entries against the sweep's `nnz(A)`, so with a
// per-product cost near the sweep's per-visit cost the crossover sits high — unlike the
// rank-ordered scatter's `DENSITY_DEN`. **Provisional**: HiGHS's constant, adopted as the starting
// point (their arm and ours differ in the touched-list emission); a fit is a forge step.
const PRICE_COL_DENSITY_NUM: usize = 3;
const PRICE_COL_DENSITY_DEN: usize = 4;

/// CSR row-view of `[A | −I]` for the hyper-sparse Devex projection (phase 2 of hyper-sparsity):
/// `ptr[r]..ptr[r+1]` spans row `r`'s entries in the struct-of-arrays
/// `col`/`val`/`rank` (flat, contiguous, no per-row `Vec` headers). With it the
/// projection `α_j = ρᵀ a_j` iterates only ρ's support against the matching rows instead of
/// sweeping every column.
///
/// **Bit-stability contract.** The dense sweep accumulates each `α_j` in the column's *storage*
/// order, which the MPS parser leaves in file order — frequently unsorted (`greenbea`: 88% of
/// columns), so a plain row-major scatter would re-associate the floating-point sums. Instead
/// every CSR entry carries its `rank` — its position within its column's storage order — and the
/// scatter sorts the touched `(column, rank)` pairs before summing, reproducing the sweep's
/// exact addition sequence for **any** file ordering. The debug gate in
/// [`Solver::compute_pivot_row`] asserts bitwise equality on every pivot.
struct RowView {
    ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
    /// Entry's position within its column's storage order (the sweep's addition order).
    rank: Vec<u32>,
}

/// Flat CSC of the `[A | −I]` column store: `idx[ptr[k]..ptr[k+1]]` / `val[ptr[k]..ptr[k+1]]` are
/// column `k`'s rows and coefficients.
///
/// **This is the column store.** It was introduced beside a `Vec<Vec<(usize, f64)>>` carrying the
/// same matrix, which it has now replaced: two representations kept in step by a comment were one
/// future writer away from a silent divergence, and the pair cost `16` bytes an entry plus a `Vec`
/// header per column where this costs `4 + 8` and none. On a 412,909-entry, 181,655-column model
/// that is ~5.7 MB against ~11 MB.
///
/// Built once from the model's own CSC and immutable thereafter. Persisted across a dive beside
/// the row view for the same reason the row view is: rebuilding it per warm child would put an
/// `O(nnz)` pass on the node path.
struct ColCsc {
    /// `ntot + 1` column starts.
    ptr: Vec<u32>,
    idx: Vec<u32>,
    val: Vec<f64>,
}

impl ColCsc {
    /// Column `k`'s rows and coefficients. The two slices are always the same length.
    #[inline]
    fn col(&self, k: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.ptr[k] as usize, self.ptr[k + 1] as usize);
        (&self.idx[a..b], &self.val[a..b])
    }

    /// Column `k`'s nonzero count, without materializing either slice.
    #[inline]
    fn col_len(&self, k: usize) -> usize {
        (self.ptr[k + 1] - self.ptr[k]) as usize
    }

    /// Total nonzeros over every column.
    #[inline]
    fn nnz(&self) -> usize {
        self.val.len()
    }

    /// Number of columns.
    #[inline]
    fn num_cols(&self) -> usize {
        self.ptr.len() - 1
    }
}

/// Build the column store: `[A | −I]` as `ptr`/`idx`/`val` over one contiguous allocation each,
/// in the model's own within-column order, so the arithmetic every consumer executes is the order
/// the model states.
///
/// Built straight from `lp`'s CSC rather than through an intermediate `Vec<Vec<(usize, f64)>>`:
/// that form cost one heap allocation per column and a 16-byte AoS pair per entry, so a consumer
/// walking many columns paid a dependent load per column before it could read a coefficient. This
/// pays none, and is smaller — `4 + 8` bytes an entry against `16` — in two streams a prefetcher
/// can follow.
fn build_col_csc(lp: &Model, n: usize, m: usize) -> ColCsc {
    let nnz = lp.val.len() + m;
    let mut ptr = Vec::with_capacity(n + m + 1);
    let mut idx = Vec::with_capacity(nnz);
    let mut val = Vec::with_capacity(nnz);
    ptr.push(0u32);
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            idx.push(u32::try_from(lp.row_idx[k]).expect("row index fits u32 (m < u32::MAX)"));
            val.push(lp.val[k]);
        }
        ptr.push(u32::try_from(idx.len()).expect("nnz fits u32"));
    }
    // the logicals: column `n + i` is `−eᵢ`.
    for i in 0..m {
        idx.push(u32::try_from(i).expect("row index fits u32 (m < u32::MAX)"));
        val.push(-1.0);
        ptr.push(u32::try_from(idx.len()).expect("nnz fits u32"));
    }
    ColCsc { ptr, idx, val }
}

/// Build the CSR row-view of the `m`-row column store `cols`. One counting pass + one fill pass;
/// within a row, entries land in ascending column order, and each carries its within-column
/// storage rank (see [`RowView`]'s bit-stability contract).
fn build_row_view(csc: &ColCsc, m: usize) -> RowView {
    let nnz: usize = csc.nnz();
    let mut ptr = vec![0usize; m + 1];
    // Every entry belongs to exactly one row, so the counting pass reads the flat index stream
    // once and never touches the column boundaries.
    for &r in &csc.idx {
        ptr[r as usize + 1] += 1;
    }
    for r in 0..m {
        ptr[r + 1] += ptr[r];
    }
    let mut col_idx = vec![0u32; nnz];
    let mut vals = vec![0.0f64; nnz];
    let mut ranks = vec![0u32; nnz];
    let mut next = ptr.clone();
    for j in 0..csc.num_cols() {
        let j32 = u32::try_from(j).expect("column index fits u32 (m, n < u32::MAX)");
        let (rows, coeffs) = csc.col(j);
        assert!(
            rows.len() < (1 << RANK_BITS),
            "column nonzero count exceeds the scatter-key rank field"
        );
        for (rank, (&r, &v)) in rows.iter().zip(coeffs).enumerate() {
            let r = r as usize;
            let k = next[r];
            next[r] += 1;
            col_idx[k] = j32;
            vals[k] = v;
            #[allow(clippy::cast_possible_truncation)] // asserted < 2^RANK_BITS above
            {
                ranks[k] = rank as u32;
            }
        }
    }
    RowView {
        ptr,
        col: col_idx,
        val: vals,
        rank: ranks,
    }
}

/// The bounded-variable primal simplex over the augmented system `[A | −I]`.
///
/// Variables are indexed `0..n` for structural columns and `n..n+m` for the `m` logical
/// (slack) columns. The logical column for row `i` is `−eᵢ` (so `A x − I s = 0`).
/// What one warm solve hands the next when a [`reopt::LpReopt`] handle keeps the solver alive
/// across a dive: the internal `[A|−I]` form, the factorization of the basis it left on, that
/// basis statement, the point it reached, and its steepest-edge weights. Everything else —
/// counters, phase records, perturbation and cost-shift state, the node's bounds — is rebuilt
/// fresh by [`Solver::build`], so a persisted solve is a stateless [`reopt::reoptimize`] minus
/// exactly the rebuild and the cold factorize (the follow-on of the reopt contract).
struct Persist {
    parts: Parts,
    basis_fact: Box<dyn Basis + Send>,
}

/// The owned, factorization-independent half of [`Persist`].
struct Parts {
    dual_tol: Vec<f64>,
    /// The `optimality_tol` `dual_tol` was derived from; a different one rebuilds it.
    optimality_tol: f64,
    row_view: Option<RowView>,
    /// The column store itself, carried for the same reason `row_view` is: rebuilding it per warm
    /// child would put an `O(nnz)` pass on the node path.
    col_csc: ColCsc,
    status: Vec<VarStatus>,
    basis: Vec<usize>,
    x: Vec<f64>,
    dse_weight: Vec<f64>,
    /// `basis_fact` factors `basis` exactly as it stands: the previous solve left on it and its
    /// updates were applied in step. False after an unrepairable singular basis.
    lu_valid: bool,
    /// The parent solve's final τ-density EWMA (`dse_cost_tau_density`): the regime the handle's
    /// `ReoptEdgeWeight::Auto` reads to pick the child's pricer. `0.0` when no τ was ever solved.
    tau_density: f64,
    /// The parent solve's storm read (`AbsorbGate::AfterStorm`): the pivot at which one of its
    /// recomputes flipped more boxed columns than the pivots since the previous recompute, if
    /// any. The storm is a property of the model's tied structure, so a child inherits it
    /// instead of re-reading it on a solve too short to see a recompute.
    absorb_armed_at: Option<u64>,
    /// The primal driver's `±` column pairs (`PrimalSimplex::pair`), carried across the children
    /// of a small-basis dive; empty when the long-step path is off.
    primal_pair: Vec<u32>,
    /// The primal pricer's per-variable weights the previous solve left on
    /// (`Pricing::take_weights`), for a child that inherits its parent's frame
    /// (`Options::primal_inherit_weights`); empty otherwise.
    primal_weight: Vec<f64>,
    /// The primal driver's exact steepest-edge weights (`PrimalSimplex::pse_weight`), carried
    /// across a handle's children; empty when the path is off.
    primal_pse_weight: Vec<f64>,
    /// The dual pricer the previous solve called through its interface, kept so a warm re-solve
    /// can continue with its state ([`DualPricer::resume`]); `None` for the loop's own pricers.
    pricer: Option<Box<dyn DualPricer>>,
}

/// How a [`Solver`] starts: from nothing (the cold and stateless-warm paths) or from the parts a
/// previous solve persisted.
enum SolverSeed {
    Fresh(Box<dyn Basis + Send>),
    /// Boxed: the parts are a page of pointers against a fresh seed's one factorization, and a
    /// seed is built once per warm solve, never per pivot.
    Persisted(Box<Persist>),
}

/// Per-column dual feasibility tolerances: `optimality_tol` scaled down on a column whose entries
/// spread far from 1, so a badly scaled column is not certified on a slack it cannot express.
fn dual_tolerances(csc: &ColCsc, n: usize, ntot: usize, opt: f64) -> Vec<f64> {
    (0..ntot)
        .map(|k| {
            let (_, vals) = csc.col(k);
            if k >= n || vals.is_empty() {
                return opt;
            }
            let (amax, amin) = vals.iter().fold((0.0f64, f64::INFINITY), |(mx, mn), &v| {
                (mx.max(v.abs()), mn.min(v.abs()))
            });
            let factor = (amax * amin).sqrt().recip().max(1.0);
            opt / factor
        })
        .collect()
}

struct Solver<'a> {
    /// The **shared per-pivot machinery** ([`SimplexCore`], Phase 4): the model in solver
    /// coordinates, the basis statement, the [`Basis`] (Seam F) / [`SolveOrchestrator`] (Seam O)
    /// seams the linear algebra runs through, the reusable FTRAN/BTRAN + pivot-row scratch, and the
    /// iteration/factorization counters. Everything a pivot needs that is *not* a strategy's own
    /// state — and it is **shared**, not owned by a backend: a solve can hand off between drivers
    /// mid-flight (the bound-flip dual phase 1 finishes on a primal cleanup over the *same*
    /// basis), so there is exactly one basis statement and the two backends take turns on it.
    core: SimplexCore<'a>,

    /// The **primal backend** ([`PrimalSimplex`], Phase 4): the primal driver's own
    /// entering/leaving rules and the per-pivot views they are handed. `PrimalSimplex<Devex,
    /// Standard>` is the shipped primal composition, named as a type.
    primal: PrimalSimplex,

    /// The **dual backend** ([`DualSimplex`], Phase 4): the dual strategies' capabilities ([`DualCaps`])
    /// and the state the dual driver maintains (steepest-edge weights and their schedule,
    /// positive-edge, perturbation, maintained reduced costs, the taboos, bound-flip phase-1
    /// bookkeeping).
    dual: DualSimplex,

    /// The progress reports' solver-side state ([`progress`]) — `None` unless
    /// [`Options::callbacks`] is not empty. Declared last: it is cold, and a solve without
    /// callbacks reads it only at a refactorization or a phase boundary.
    progress: Option<progress::ProgressState>,
}

impl<'a> Solver<'a> {
    /// The seven per-pivot components **this** solve runs with, by name. Reported on
    /// [`Solution::composition`] so the answer names the components that produced it.
    ///
    /// It reads the solver's own components and the dual capabilities it was built with, so it
    /// is the composition that *executed* — not a table describing what should have executed.
    /// Built once per solve, never per pivot.
    fn composition(&self) -> String {
        let primal = [
            self.core.basis_fact.name(),
            self.primal.pricer.name(),
            self.primal.ratio.name(),
            self.core.orchestrator.name(),
        ];
        composition_name(primal, &self.dual.caps)
    }

    fn new(
        lp: &'a Model,
        opts: &'a Options,
        basis_fact: Box<dyn Basis + Send>,
        pricer: Box<dyn Pricing + Send>,
        ratio: Box<dyn RatioTest + Send>,
        orchestrator: Box<dyn SolveOrchestrator + Send>,
        dual: DualStrategies,
    ) -> Self {
        Self::build(
            lp,
            opts,
            SolverSeed::Fresh(basis_fact),
            pricer,
            ratio,
            orchestrator,
            dual,
        )
    }

    /// Construct a solver from `seed`: everything a solve needs, with the internal form, the
    /// factorization, the basis and the edge weights either built fresh or taken over from a
    /// previous solve's [`Persist`]. The node bounds, costs, counters and phase records are always
    /// fresh — a persisted solve differs from a fresh one only in what it did not have to rebuild.
    fn build(
        lp: &'a Model,
        opts: &'a Options,
        seed: SolverSeed,
        mut pricer: Box<dyn Pricing + Send>,
        ratio: Box<dyn RatioTest + Send>,
        orchestrator: Box<dyn SolveOrchestrator + Send>,
        dual: DualStrategies,
    ) -> Self {
        let n = lp.num_cols();
        let m = lp.num_rows();
        let ntot = n + m;
        let (mut basis_fact, mut kept): (Box<dyn Basis + Send>, Option<Parts>) = match seed {
            SolverSeed::Fresh(b) => (b, None),
            SolverSeed::Persisted(p) => {
                let p = *p;
                (p.basis_fact, Some(p.parts))
            }
        };
        // A warm re-solve continues with the previous solve's interface pricer when it is the one
        // this solve selects; the warm entry then tells it whether the basis is the one it left.
        let kept_pricer = kept.as_mut().and_then(|k| k.pricer.take());
        let (dual_pricer, pricer_resume_pending) = match (dual.pricer, kept_pricer) {
            (Some(new), Some(old)) if old.name() == new.name() => (Some(old), true),
            (new, _) => (
                new.map(|mut p| {
                    p.start(m);
                    p
                }),
                false,
            ),
        };
        if let Some(k) = &kept {
            assert_eq!(
                k.status.len(),
                ntot,
                "persisted parts are for a model of {} variables, this one has {ntot}",
                k.status.len()
            );
        }
        pricer.reset(ntot);
        // thread the opt-in column-scatter U-back-solve into the factorization (no-op for any
        // factorization but `SparseLu`; default off so the shipped path is byte-for-byte unchanged).
        // thread the sampled col-class density observation the same way (default off — the
        // time-strided carry ships; same scan budget either way, so `false` is byte-identical).
        basis_fact.set_col_obs_sampled(opts.density_sampling);
        basis_fact.set_u_back_colscatter(opts.u_back_column_scatter);
        // thread the opt-in append Forrest-Tomlin-update scheme the same way (default off —
        // the carry's bump retriangularization ships; the scheme is the raced challenger).
        basis_fact.set_ft_scheme_append(opts.ft_scheme_append);
        // ...and the packed scheme — the shipped default since
        // ADR 0074 (the packed FT-update scheme is the shipped default) — applied after
        // `append`, on which an explicit request keeps precedence.
        basis_fact.set_ft_scheme_packed(opts.ft_scheme_packed);
        // Commit B: arm the column-driven FT-update delete bookkeeping (default off — the
        // row-driven carry ships; byte-identical when on).
        basis_fact.set_ft_update_column_u(opts.column_driven_update);
        // arm the consumption-aware adjacency guard (no-op unless the column-driven delete is
        // also on — it is the every-update consumer the relaxed guard is tuned for). The orphan form
        // (guard on, delete off) is inert; the CLI rejects it loudly, and this documents the invariant
        // for any programmatic caller so a silently-inert config can't hide (the flag-pinning rule).
        debug_assert!(
            !opts.column_driven_consumption_guard || opts.column_driven_update,
            "column_driven_consumption_guard requires column_driven_update — the relaxed patch guard is inert \
             without the column-driven delete it is tuned for"
        );
        basis_fact.set_adj_guard_consumption(opts.column_driven_consumption_guard);
        // arm the anchored column store (default off — the sorted U-position store ships).
        // It supersedes the width guard rather than composing with it: under the anchored labels the
        // patch has no width term left to trade, so `column_driven_consumption_guard` becomes inert.
        debug_assert!(
            !opts.column_driven_anchor || opts.column_driven_update,
            "column_driven_anchor requires column_driven_update — the anchored store's payoff IS the \
             column-driven above-window pass it keeps warm"
        );
        basis_fact.set_u_anchor(opts.column_driven_anchor);
        // the shifted-row append reads the nonzeros the elimination already walked past
        // (default off — the second window gather is the carry). Independent of every other FT seam:
        // the elimination runs unconditionally, so there is no arming flag to pin alongside it.
        basis_fact.set_ft_shift_rides_elim(opts.shift_in_elimination);

        // The weighted leaving rules are dual-only; the row-weight vector is allocated only when both
        // the dual driver and a weighted pricer are selected, so every other path (the primal default,
        // dual+Dantzig) carries no edge state and pays neither the storage nor the per-pivot upkeep.
        //
        // The pricer's capabilities decide both: `edge_weights` the *vector*, `steepest_edge` the
        // DSE-only `τ` scratch. Devex sets the first and clears the second.
        let weights_enabled = opts.driver == Driver::Dual && dual.caps.edge_weights;
        let dse_enabled = opts.driver == Driver::Dual && dual.caps.steepest_edge;
        // positive-edge is a dual leaving-row filter; meaningful only under the dual driver.
        // Allocating the `w` buffer only when armed keeps the base solve byte-for-byte unchanged.
        // A pricer called through its interface owns the whole choice, so the positive-edge
        // preference — a filter over the loop's own pricers' candidates — is not armed for it.
        let positive_edge_enabled =
            opts.driver == Driver::Dual && opts.dual.positive_edge.enabled && dual_pricer.is_none();
        // The maintained CHUZR sweep and the candidate set share one violation cache; either
        // arm turns the touch sites on. Resolved once so the hot sites test one bool.
        let chuzr_sweep_maintained =
            opts.driver == Driver::Dual && opts.row_choice_sweep == ChuzrSweep::Maintained;
        // An explicitly armed candidate set (the slipstream member) wins over the merit-cutoff
        // list, so the set's pins and its race arm keep their meaning under the list's default;
        // both ride the cache.
        let chuzr_set_enabled = opts.driver == Driver::Dual && opts.slipstream_candidate_set;
        let chuzr_list_enabled =
            opts.driver == Driver::Dual && opts.row_choice_cutoff_list && !chuzr_set_enabled;
        let chuzr_viol_enabled = chuzr_set_enabled || chuzr_sweep_maintained || chuzr_list_enabled;

        // Internal cost: minimize. Flip sign for a maximization model.
        let sign = match lp.sense {
            Sense::Minimize => 1.0,
            Sense::Maximize => -1.0,
        };
        let mut cost = vec![0.0; ntot];
        for (c, &oj) in cost.iter_mut().zip(&lp.obj) {
            *c = sign * oj;
        }

        // Boxes: structural from column bounds, logical from row bounds.
        let mut lo = vec![0.0; ntot];
        let mut hi = vec![0.0; ntot];
        lo[..n].copy_from_slice(&lp.col_lower);
        hi[..n].copy_from_slice(&lp.col_upper);
        lo[n..].copy_from_slice(&lp.row_lower);
        hi[n..].copy_from_slice(&lp.row_upper);

        // A fresh solver builds its column store (and its row view) here; a persisted one takes
        // them over. The build is work the solve pays, counted below.
        let fresh_build = kept.is_none();

        // Column store for `[A | −I]`.
        let (
            dual_tol,
            row_view,
            col_csc,
            status,
            basis,
            x,
            dse_weight,
            lu_valid,
            tau_density,
            absorb_armed_at,
            primal_pair,
            primal_weight,
            primal_pse_weight,
        ) = match kept {
            Some(k) => {
                let dual_tol = if k.optimality_tol == opts.optimality_tol {
                    k.dual_tol
                } else {
                    dual_tolerances(&k.col_csc, n, ntot, opts.optimality_tol)
                };
                let row_view = match (pricer.needs_pivot_row(), k.row_view) {
                    (true, None) => Some(build_row_view(&k.col_csc, m)),
                    (true, rv) => rv,
                    (false, _) => None,
                };
                // Edge weights are dual-only and row-indexed; a persisted set is the previous
                // solve's exact weights for the basis it left on, kept when the pricer wants them.
                let dse_weight = if weights_enabled && k.dse_weight.len() == m {
                    k.dse_weight
                } else if weights_enabled {
                    vec![1.0; m]
                } else {
                    Vec::new()
                };
                (
                    dual_tol,
                    row_view,
                    k.col_csc,
                    k.status,
                    k.basis,
                    k.x,
                    dse_weight,
                    k.lu_valid,
                    k.tau_density,
                    k.absorb_armed_at,
                    k.primal_pair,
                    k.primal_weight,
                    k.primal_pse_weight,
                )
            }
            None => {
                let col_csc = build_col_csc(lp, n, m);
                let dual_tol = dual_tolerances(&col_csc, n, ntot, opts.optimality_tol);
                // start from the all-logical basis: every structural nonbasic at its lower bound
                let mut status = vec![VarStatus::Nonbasic(NonbasicAt::Lower); ntot];
                for i in 0..m {
                    status[n + i] = VarStatus::Basic;
                }
                let row_view = pricer
                    .needs_pivot_row()
                    .then(|| build_row_view(&col_csc, m));
                // Edge weights are dual-only and row-indexed; allocate (to unit) only when the dual
                // driver runs a weighted pricer, so Dantzig — primal or dual — pays no storage at all.
                let dse_weight = if weights_enabled {
                    vec![1.0; m]
                } else {
                    Vec::new()
                };
                (
                    dual_tol,
                    row_view,
                    col_csc,
                    status,
                    (n..ntot).collect(),
                    vec![0.0; ntot],
                    dse_weight,
                    false,
                    0.0,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            }
        };

        // The work count starts with what the build walked — the column store's entries and its
        // row view's, written once on a fresh solver — and reads the factorization's own count
        // as differences from where this solve found it.
        let build_work = if fresh_build {
            (col_csc.idx.len() + ntot + row_view.as_ref().map_or(0, |v| v.col.len())) as u64
        } else {
            0
        };
        let lu_work_base = basis_fact.work();

        Self {
            // The shared per-pivot machinery (Phase 4). Same initial values, same order —
            // only their home moved, so the constructed state is byte-identical.
            core: SimplexCore {
                lp,
                opts,
                n,
                m,
                ntot,
                cost,
                lo,
                hi,
                dual_tol,
                status,
                basis,
                x,
                lu_valid,
                basis_fact,
                orchestrator,
                rhs_buf: vec![0.0; m],
                out_buf: vec![0.0; m],
                e_buf: SparseVec::zeros(m),
                rho_buf: SparseVec::zeros(m),
                rho_row: None,
                xb_epoch: 0,
                long_step_flip_sparse: opts.long_step_flip_sparse,
                bfrt_rhs: vec![0.0; m],
                bfrt_col: vec![0.0; m],
                bfrt_touched: Vec::new(),
                bfrt_rhs_sp: SparseVec::zeros(m),
                bfrt_col_sp: SparseVec::zeros(m),
                col_rhs_buf: SparseVec::zeros(m),
                col_out_buf: SparseVec::zeros(m),
                col_support: Vec::new(),
                col_support_valid: false,
                col_pool: Vec::new(),
                col_out_lent: false,
                alpha_buf: vec![0.0; ntot],
                row_view,
                col_csc,
                scatter_buf: Vec::new(),
                // the per-column bucket regroup. `col_count`/`col_cursor` are indexed by
                // column so they are `ntot`-sized; `scatter_dst` grows to the product count.
                scatter_dst: Vec::new(),
                col_count: vec![0; ntot],
                col_cursor: vec![0; ntot],
                alpha_touched: Vec::new(),
                alpha_bits: vec![0u64; ntot.div_ceil(64)],
                price_accumulate_projections: 0,
                alpha_dense: false,
                #[cfg(feature = "iter-profile")]
                proj_sparse_arm: 0,
                #[cfg(feature = "iter-profile")]
                proj_dense_arm: 0,
                #[cfg(feature = "iter-profile")]
                proj_rho_supp_sum: 0,
                #[cfg(feature = "iter-profile")]
                proj_dense_visited: 0,
                #[cfg(feature = "iter-profile")]
                proj_alpha_nnz_sum: 0,
                #[cfg(feature = "iter-profile")]
                proj_alpha_ntot_sum: 0,
                #[cfg(feature = "iter-profile")]
                proj_alpha_sparse_calls: 0,
                #[cfg(feature = "iter-profile")]
                proj_dense_multiplied: 0,
                #[cfg(feature = "iter-profile")]
                xb_asm_nanos: 0,
                #[cfg(feature = "iter-profile")]
                xb_ftran_nanos: 0,
                #[cfg(feature = "iter-profile")]
                xb_scatter_nanos: 0,
                #[cfg(feature = "iter-profile")]
                xb_calls: 0,
                #[cfg(feature = "iter-profile")]
                xb_cols_deref: 0,
                #[cfg(feature = "iter-profile")]
                xb_nnz_touched: 0,
                iters: 0,
                work: build_work,
                lu_work_base,
                work_cap: u64::MAX,
                round_iter_cap: u64::MAX,
                pricing_tol_factor: 1.0,
                stall_since_commit: 0,
                max_stall_since_commit: 0,
                deadline: opts
                    .time_limit
                    .and_then(|secs| crate::lp::deadline::after(std::time::Instant::now(), secs)),
                residual_refactorizes: 0,
                drift_refactorizes: 0,
                pivot_threshold_escalations: 0,
                eta_budget_refactorizes: 0,
                refactorizes: 0,
                lu_fill_peak: 0,
                lu_fill_first: 0,
                lu_fill_sum: 0,
                xb_resyncs: 0,
                xb_lc_skip_run: 0,
                xb_lc_skips_left: 0,
                xb_adaptive_skips: 0,
                xb_pp_skip_run: 0,
                xb_pp_skips_left: 0,
                xb_periodic_skips: 0,
                xb_last_drift: 0.0,
                #[cfg(feature = "stats")]
                xb_lc_drift_max: 0.0,
                #[cfg(feature = "stats")]
                xb_lc_drift_buckets: [0; 6],
                #[cfg(feature = "stats")]
                xb_pp_drift_max: 0.0,
                #[cfg(feature = "stats")]
                xb_pp_drift_buckets: [0; 6],
                xb_sparse_folds: 0,
                xb_periodic_resyncs: 0,
                singular_repairs: 0,
                repaired_pivots: Vec::new(),
                other_refactorizes: 0,
                #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
                entering_ftran_nanos: 0,
                #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
                entering_ftran_calls: 0,
                #[cfg(feature = "ftran-profile")]
                col_ftran_result_hist: [0; 20],
                #[cfg(feature = "ftran-profile")]
                col_ftran_below_k: 0,
                #[cfg(feature = "ftran-profile")]
                col_ftran_input_nnz: 0,
                #[cfg(feature = "ftran-profile")]
                col_ftran_seq: Vec::new(),
                #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
                factorize_nanos: 0,
                #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
                factorize_samples: Vec::new(),
                singular_basis: false,
                infeasible_point: false,
                refactor_churn: false,
                stopped_by: None,
                crash_seated: 0, // set by construct_crash_start when lp.simplex.method.primal.start_crash arms it
                startup_no_repair: false, // armed only around a donated-basis startup factorize
                crash_abandoned: false, // set if a singular crash basis is abandoned
                phase1_dual_handoff: false,
                warm_restart_abandoned: false, // set if a singular warm restore is abandoned
                phases: PhaseBreakdown::default(),
            },
            // The primal backend's strategies + per-pivot views (Phase 4). Same initial
            // values in the same relative order — only their home moved.
            primal: PrimalSimplex {
                pricer: {
                    // a child that inherits its parent's frame prices from the weights the
                    // previous solve on this handle left (`Options::primal_inherit_weights`).
                    let mut pricer = pricer;
                    if opts.primal_inherit_weights && !primal_weight.is_empty() {
                        pricer.restore_weights(primal_weight);
                    }
                    pricer
                },
                ratio,
                basic_value_buf: vec![0.0; m],
                basic_lower_buf: vec![0.0; m],
                basic_upper_buf: vec![0.0; m],
                reduced_buf: vec![0.0; ntot],
                status_view: vec![None; ntot],
                d: Vec::new(),
                infeas: Vec::new(),
                infeas_mark: Vec::new(),
                pair: primal_pair,
                breakpoints: Vec::new(),
                flipped_rows: Vec::new(),
                flip_col: Vec::new(),
                pair_flips: 0,
                rhs_perturb: Vec::new(),
                rhs_perturbed: 0,
                pse_weight: primal_pse_weight,
                pse_y: Vec::new(),
                pse_w: Vec::new(),
                pse_v: Vec::new(),
                cycle_hash: 0,
                cycle_visited: std::collections::HashSet::new(),
                cycle_last: None,
                cycle_taboo: Vec::new(),
                cycle_masked: Vec::new(),
                cycle_bad: Vec::new(),
                cycle_breaks: 0,
                stall_bounds: Vec::new(),
                phase1_widened: false,
                stall_perturbations: 0,
                phase1_verdict_threshold: 0.0,
            },
            // The dual backend's strategies + the state they maintain (Phase 4), likewise.
            dual: DualSimplex {
                dse_sustain_active: opts.dual.dse.sustain
                    && m >= opts
                        .dual
                        .dse
                        .sustain_min_rows
                        .unwrap_or(DSE_SUSTAIN_MIN_ROWS),
                caps: dual.caps,
                pricer_view: if dual_pricer.is_some() {
                    vec![0.0; m]
                } else {
                    Vec::new()
                },
                pricer_tau: SparseVec::zeros(
                    if dual_pricer.as_ref().is_some_and(|p| p.requests().tau) {
                        m
                    } else {
                        0
                    },
                ),
                pricer_rho_norm2: 0.0,
                pricer_fallbacks: 0,
                pricer: dual_pricer,
                pricer_resume_pending,
                dse_rechooses: 0,
                dse_recomputes: 0,
                dse_batched_recomputes: 0,
                dse_refactor_sweeps: 0,
                dse_exact_writes: 0,
                perturb_bound_flip_applied: 0,
                perturb_before_phase1_applied: 0,
                perturb_warm_entry_applied: 0,
                perturb_warm_entry_declined: 0,
                perturb_basic_applied: 0,
                perturb_nonbasic_applied: 0,
                #[cfg(feature = "iter-profile")]
                dse_sweep_sparse_hits: 0,
                #[cfg(feature = "iter-profile")]
                dse_sweep_visited: 0,
                #[cfg(feature = "iter-profile")]
                dse_sweep_scanned: 0,
                last_dse_recompute_iter: 0,
                dse_max_divergence: 1.0,
                #[cfg(feature = "stats")]
                validation_btran_count: 0,
                bfrt_frac_ewma: std::cell::Cell::new(0.0),
                #[cfg(feature = "stats")]
                bfrt_bp_total: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_bp_consumed: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_calls: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_bp_fixed: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_bp_fixed_logical: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_fixed_won_logical: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_scanned_total: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_scanned_fixed: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_fixed_won: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_g1_nonboxed: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_g1_absorb: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                bfrt_multi_group: std::cell::Cell::new(0),
                #[cfg(feature = "stats")]
                validation_btran_support_sum: 0,
                #[cfg(feature = "stats")]
                validation_btran_sparse_routable: 0,
                #[cfg(feature = "stats")]
                validation_btran_routed_sparse: 0,
                dse_cost_tau_density: tau_density,
                dse_cost_ep_density: 0.0,
                dse_cost_aq_density: 0.0,
                dse_cost_ap_density: 0.0,
                dse_cost_costly_iters: 0,
                dse_cost_eval_iters: 0,
                dse_cost_measure_max: 0.0,
                // the switch is armed only where it could ever act — the dual driver running
                // steepest-edge. Under any other pricer the flag stays down, so the sensor is never
                // maintained and the latch can never close.
                dse_abandon_armed: dse_enabled && opts.dual.dse.abandon,
                dse_abandoned: false,
                dse_abandon_iter: 0,
                dse_abandon_costly_iters: 0,
                // armed by the warm entry alone (`warm_run_persist`), never at construction.
                reopt_tau_guard_armed: false,
                reopt_tau_guard_min_pivots: opts.reopt_tau_guard_min_pivots,
                reopt_tau_guard_tripped: false,
                #[cfg(feature = "stats")]
                chuzr_sweep_calls: 0,
                #[cfg(feature = "stats")]
                chuzr_sweep_nanos: 0,
                #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
                tau_ftran_nanos: 0,
                #[cfg(feature = "ftran-profile")]
                validation_btran_nanos: 0,
                #[cfg(any(feature = "ftran-profile", feature = "iter-profile"))]
                dse_recompute_nanos: 0,
                #[cfg(feature = "ftran-profile")]
                dse_recompute_samples: Vec::new(),
                #[cfg(feature = "iter-profile")]
                p1bf_setup_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1bf_correct_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1bf_recompute_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1bf_phase2_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1bf_count_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1bf_restore_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1sw_entry_infeas: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1sw_entry_infeas_max: std::cell::Cell::new(0.0),
                #[cfg(feature = "iter-profile")]
                p1bf_rounds: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                p1bf_flips: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_project_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_choose_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_rebuild_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_dirty_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_scan_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_maint_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_vbtran_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_rechoices: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_dirty_drained: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_list_scanned: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_rb_above: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_rb_tied: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_chuzr_rb_band: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_collect_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                collect_sparse_arm: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                collect_dense_arm: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                collect_visited: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_walk_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_rtfb_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_rtfb_calls: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_flip_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_pivot_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_upd_duals_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_absorb_full_walks: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_absorb_full_walk_entries: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_absorb_full_walk_absorbed: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_dse_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_xfold_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_ftupd_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_ptail_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_ptail_rebuild_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_ptail_longchain_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_ptail_periodic_nanos: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_hb_calls: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_hb_g0_stop: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_hb_g0_nonboxed: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_ours_flipped: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_flip_hb_stop: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_g0_ours_sum: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_g0_hb_sum: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_groups_flipped: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_degen_flips: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_flip_rows: std::cell::Cell::new(0),
                #[cfg(feature = "iter-profile")]
                ip_flip_ftrans: std::cell::Cell::new(0),
                bound_flips: 0,
                bound_flip_steps: 0,
                farkas_seed: None,
                perturb: Vec::new(),
                entering_cost_shifts: 0,
                recompute_dual_flips: 0,
                recompute_dual_shifts: 0,
                absorb_armed: absorb_armed_at.is_some(),
                absorb_armed_at,
                recompute_at_iters: 0,
                absorbed_in_interval: Vec::new(),
                absorb_candidates: Vec::new(),
                absorb_candidates_valid: false,
                absorb_zero_step: false,
                absorb_standing: Vec::new(),
                absorb_standing_mark: Vec::new(),
                absorb_once_deferred: 0,
                absorbed_shift: Vec::new(),
                absorb_bounded_deferred: 0,
                #[cfg(feature = "stats")]
                first_recompute_flips: 0,
                #[cfg(feature = "stats")]
                first_recompute_iters: 0,
                #[cfg(feature = "stats")]
                first_recompute_seen: false,
                perturb_declined: false,
                recompute_perturbations: 0,
                strip_rounds: 0,
                strip_flips: 0,
                exact_cleanup_pivots: 0,
                stale_after_repair: 0,
                strip_reshifts: 0,
                d_predates_strip: false,
                phase1_stale_entries: 0,
                phase1_strip_recomputes: 0,
                dse_weight,
                // The `τ` scratch is steepest-edge's alone: Devex has no second solve to hold.
                dse_tau: SparseVec::zeros(if dse_enabled { m } else { 0 }),
                // The reference set is built lazily at the first Devex pivot — empty is the "no
                // framework yet" state, so there is nothing to allocate here for any pricer.
                devex_reference: Vec::new(),
                devex_pivotal_exact: 1.0,
                devex_framework_iters: 0,
                devex_iters: 0,
                devex_resets: 0,
                ft_update_rejected: false,
                positive_edge_compatible: if positive_edge_enabled {
                    vec![false; m]
                } else {
                    Vec::new()
                },
                positive_edge_w: if positive_edge_enabled {
                    vec![0.0; m]
                } else {
                    Vec::new()
                },
                positive_edge_agg: if positive_edge_enabled {
                    vec![0.0; m]
                } else {
                    Vec::new()
                },
                positive_edge_next_refresh: 0,
                positive_edge_overrides: 0,
                bland_picks: 0,
                ordinary_picks: 0,
                bound_flip_phase1_fell_back: false,
                bound_flip_handoff_iters: 0,
                phase1_stall_cap: None,
                phase1_stall_abandons: 0,
                phase1_abandoned_wall_secs: 0.0,
                phase1_abandoned_iters: 0,
                bound_flip_handoff_cap: None,
                pace_armed_at: 0,
                pace_samples: Vec::new(),
                pace_bad_streak: 0,
                pace_peak: 0,
                pace_peak_at: 0,
                pace_check_trip_iter: 0,
                phase1_coldstart_flippable: 0,
                phase1_coldstart_shiftable: 0,
                phase1_routed_costshift: false,
                dual_fresh_factors: false,
                dual_taboo_rows: vec![false; m],
                // the CHUZR candidate set — allocated only when armed (dual + opt-in);
                // `chuzr_set_epoch: MAX` forces the first CHUZR to rebuild (= one full sweep).
                // The violation cache serves both the set arm and the maintained sweep; the
                // bitset rides with it (the note sites keep both, `⌈m/64⌉` words).
                chuzr_bits: if chuzr_viol_enabled {
                    vec![0u64; m.div_ceil(64)]
                } else {
                    Vec::new()
                },
                chuzr_viol: if chuzr_viol_enabled {
                    vec![0.0; m]
                } else {
                    Vec::new()
                },
                chuzr_set_epoch: u64::MAX,
                chuzr_set_enabled,
                chuzr_list_enabled,
                chuzr_list: Vec::new(),
                chuzr_reserve: Vec::new(),
                chuzr_tied: Vec::new(),
                chuzr_order: Vec::new(),
                chuzr_list_mark: if chuzr_list_enabled {
                    vec![0u8; m]
                } else {
                    Vec::new()
                },
                chuzr_dirty: Vec::new(),
                chuzr_cutoff: 0.0,
                chuzr_list_dense: false,
                chuzr_col_density: 0.0,
                chuzr_weights_epoch: 0,
                chuzr_list_weights_epoch: u64::MAX,
                chuzr_list_scans: 0,
                chuzr_list_rebuilds: 0,
                chuzr_list_refreshes: 0,
                chuzr_list_cutoff_rebuilds: 0,
                chuzr_set_scans: 0,
                chuzr_viol_enabled,
                chuzr_sweep_maintained,
                // The fused dense folds serve the maintained sweep and the list arm (which queues
                // its rows inline there); the set arm needs every touched row to pass through
                // `chuzr_note_row`.
                chuzr_gap_fused: chuzr_sweep_maintained && !chuzr_set_enabled,
                chuzr_maintained_scans: 0,
                chuzr_taboo_rescans: 0,
                // visited-basis taboo: dual-only anti-cycling state. The hash is seeded from the
                // starting basis at dual-loop entry (`rehash_basis`); the visited set and the cycle-taboo
                // mask are allocated empty here and only the dual driver ever touches them.
                dual_basis_hash: 0,
                dual_visited_bases: std::collections::HashSet::new(),
                dual_last_cycle_iter: None,
                dual_cycle_taboo: if opts.driver == Driver::Dual {
                    vec![false; m]
                } else {
                    Vec::new()
                },
                dual_cycle_breaks: 0,
                #[cfg(feature = "stats")]
                degenerate_dual_pivots: 0,
                #[cfg(feature = "stats")]
                zero_primal_step_pivots: 0,
                #[cfg(feature = "stats")]
                recompute_wrongsign_buckets: [0; 4],
                #[cfg(feature = "stats")]
                recompute_wrongsign_max: 0.0,
                // the maintained reduced costs exist only for the dual loop; the primal pays
                // neither the memory nor the per-refactorize recompute.
                dual_d: if opts.driver == Driver::Dual {
                    vec![0.0; ntot]
                } else {
                    Vec::new()
                },
                dual_d_valid: false,
                small_pivot_rejects: std::cell::Cell::new(0),
                unresolved_pivot_rejects: 0,
                pivot_floor: std::cell::Cell::new(0.0),
                small_pivot_relaxed: std::cell::Cell::new(false),
                crossing_cap_clamps: std::cell::Cell::new(0),
                bfrt_g1_absorb_skips: std::cell::Cell::new(0),
                crossing_cap_wide_ties: std::cell::Cell::new(0),
                absorbed_crossings: 0,
                absorb_sparse_candidate_walks: 0,
                absorb_standing_walks: 0,
            },
            progress: (!opts.callbacks.is_empty()).then(progress::ProgressState::new),
        }
    }

    /// True when the solve has exhausted a resource cap: the [`Options::max_iters`] iteration cap
    /// or the [`Options::time_limit`] wall-clock deadline, or the internal bound-flip post-handoff
    /// budget ([`bound_flip_handoff_cap`](DualSimplex::bound_flip_handoff_cap)) when armed. All
    /// exit with [`Status::IterationLimit`] — "cap hit, no answer", never a false status. The clock
    /// is read only when a deadline is armed (`None` short-circuits), and only once per simplex
    /// iteration (the loop tops), so the unlimited path pays one branch. The internal budget is
    /// `None` on every non-fallback path, so it costs one extra branch there.
    // True when the solve has exhausted a resource cap: the [`Options::max_iters`] iteration cap
    // or the [`Options::time_limit`] wall-clock deadline, or the internal bound-flip
    // post-handoff budget ([`bound_flip_handoff_cap`](DualSimplex::bound_flip_handoff_cap)) when armed.
    // All exit with [`Status::IterationLimit`] — "cap hit, no answer", never a false status. The
    // clock is read only when a deadline is armed (`None` short-circuits), and only once per simplex
    // iteration (the loop tops), so the unlimited path pays one branch. The internal budget is `None`
    // on every non-fallback path (the entire broad-9), so it costs one extra branch there.
    fn hit_resource_limit(&self) -> bool {
        self.core.iters >= self.core.opts.max_iters
            || self.core.iters >= self.core.round_iter_cap
            || (self.core.work_cap != u64::MAX && self.core.work_done() >= self.core.work_cap)
            || self
                .dual
                .bound_flip_handoff_cap
                .is_some_and(|c| self.core.iters >= c)
            || self
                .core
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
    }

    /// Snapshot the counters a phase boundary needs: `(iters, refactorizes, start)`. Paired with
    /// [`phase_delta`](Self::phase_delta) around each phase call in [`run`](Self::run).
    fn phase_snap(&self) -> (u64, u64, std::time::Instant) {
        (
            self.core.iters,
            self.core.refactorizes,
            std::time::Instant::now(),
        )
    }

    /// The [`PhaseStats`] accumulated since the matching [`phase_snap`](Self::phase_snap).
    fn phase_delta(&self, snap: (u64, u64, std::time::Instant)) -> PhaseStats {
        PhaseStats {
            iters: self.core.iters - snap.0,
            wall_secs: snap.2.elapsed().as_secs_f64(),
            refactorizes: self.core.refactorizes - snap.1,
        }
    }
}

/// The dual ratio test's **breakpoint** for an eligible nonbasic `j`: how far the dual step can
/// grow before `d̄_j` reaches the zero that would break its sign condition. The step drives an
/// eligible `d̄_j` **toward** zero, so the distance is the *signed* reduced cost in the direction its
/// seat requires — `d̄_j` at Lower (wants `≥ 0`), `−d̄_j` at Upper (wants `≤ 0`) — over the pivotal
/// magnitude `|s·α_pj|`.
///
/// A **wrong-signed** `d̄_j` beyond the dual-feasibility tolerance is a dual infeasibility: it has
/// *already* crossed zero, so its breakpoint is **0** — it blocks the step at once and is the first
/// candidate to enter, which is what repairs it (`relax = dual·move + Td`, negative ⇒ the
/// candidate's breakpoint is `≤ 0` ⇒ the first group). Reflecting it with `|d̄_j / s·α_pj|` instead
/// would read a dual-infeasible candidate as a feasible one the same distance on the *other* side:
/// the step could pass it, and each pass **doubles** its infeasibility (`−ε → −ε − θ|α| ≥ −2ε`),
/// which can spread tiny seeds across thousands of columns within a few hundred pivots and leave
/// the dual loop walking a dual-infeasible basis.
///
/// A wrong sign **inside** the tolerance is not an infeasibility (priced at the relaxed
/// `(dual·move + Td)/α > 0`, never forced first) and keeps the reflected `|d̄_j|/|s·α|` — a small positive
/// breakpoint. Forcing those too costs pivots: every step then becomes a zero-step entry of a
/// tolerance-level overshoot the BFRT band had just made. The doubling an inside-tolerance
/// reflection can still do is capped: four passes and it is past `tol`, forced, entered, gone. A
/// free nonbasic (`Zero`, eligible in both directions) keeps `|d̄_j|`: its sign condition is `d̄_j
/// = 0`, which either direction can hit.
// A **wrong-signed** `d̄_j` beyond the dual-feasibility tolerance is a dual infeasibility: it has
// *already* crossed zero, so its breakpoint is **0** — it blocks the step at once and is the first
// candidate to enter, which is what repairs it (the same admission test HiGHS runs: `relax = dual·move + Td`,
// negative ⇒ the candidate's breakpoint is `≤ 0` ⇒ the first group). The carry reflected it with `|d̄_j / s·α_pj|`
// instead, reading a dual-infeasible candidate as a feasible one the same distance on the
// *other* side: the step could pass it, and each pass **doubled** its infeasibility
// (`−ε → −ε − θ|α| ≥ −2ε`). On dano3mip's presolved shape that amplified 1e-7 seeds to `0.17`
// across thousands of columns within a few hundred pivots, the "dual" loop walked a
// dual-infeasible basis with no monotone objective, and the 13× blowup of followed.
//
// A wrong sign **inside** the tolerance is not an infeasibility (HiGHS prices it at the relaxed
// `(dual·move + Td)/α > 0`, never forcing it first) and keeps the carry's reflected `|d̄_j|/|s·α|`
// — a small positive breakpoint. Forcing those too was measured a pure cost: traininstance6
// 182 → 519 pivots, 25fv47 2833 → 3077, fastxgemm 1450 → 1533, every step then a zero-step entry
// of a tolerance-level overshoot the BFRT band had just made. The doubling an inside-tolerance
// reflection can still do is capped: four passes and it is past `tol`, forced, entered, gone.
// A free nonbasic (`Zero`, eligible in both directions) keeps `|d̄_j|`: its sign condition is
// `d̄_j = 0`, which either direction can hit.
#[inline(always)]
fn dual_breakpoint_ratio(at: NonbasicAt, dj: f64, sa: f64, tol: f64) -> f64 {
    let dist = dual_sign_distance(at, dj);
    if dist < -tol {
        return 0.0;
    }
    (dist / sa).abs()
}

/// A nonbasic's signed distance to its dual-feasibility boundary on the reduced-cost axis —
/// positive on the feasible side, negative once it has crossed. The quantity the breakpoint ratio
/// reflects and the crossing cap budgets.
#[inline(always)]
fn dual_sign_distance(at: NonbasicAt, dj: f64) -> f64 {
    match at {
        NonbasicAt::Lower => dj,
        NonbasicAt::Upper => -dj,
        NonbasicAt::Zero => dj.abs(),
    }
}

/// The crossing allowance a candidate carries into the tie windows: a full tolerance by default,
/// and under the cap what remains of it after the distance it has already crossed (never below zero
/// — a candidate past the tolerance is forced first anyway).
// The crossing allowance a candidate carries into the tie windows: a full tolerance under the
// carry, and under the cap what remains of it after the distance it has already crossed
// (never below zero — a candidate past the tolerance is forced first anyway).
#[inline(always)]
fn dual_crossing_margin(dist: f64, feas: f64, cap: bool, clamps: &mut u64) -> f64 {
    if cap && dist < 0.0 {
        *clamps += 1; // the cap's firing observable: a candidate budgeted below a full tolerance
        (feas + dist).max(0.0)
    } else {
        feas
    }
}

/// The dual ratio test's **tie windows** around an incumbent `(best_ratio, best_pivot)` for a
/// candidate with pivot magnitude `pivot`: `below` is how far under the incumbent's ratio the
/// candidate may sit and still count as tied (the incumbent enters, the candidate is passed and
/// overshoots by `pivot·(best_ratio − ratio)`); `above` how far over (the candidate enters, the
/// incumbent is passed and overshoots by `best_pivot·(ratio − best_ratio)`). A relative `feas·(1 +
/// best_ratio)` band on the ratio axis on both sides is, on the reduced-cost axis, `feas·(1 +
/// ratio)·|α|` — past the dual tolerance by orders of magnitude whenever the ratio or the pivot is
/// large, so the test itself would *manufacture* dual infeasibilities the repairs then had to flip
/// or force out. Each window is therefore capped at `feas / <pivot of the one that would
/// overshoot>`, so the passed candidate crosses its sign by at most `feas` (a `Td`-bounded tie
/// group, in our tie form).
// The dual ratio test's **tie windows** around an incumbent `(best_ratio, best_pivot)` for a
// candidate with pivot magnitude `pivot`: `below` is how far under the incumbent's ratio
// the candidate may sit and still count as tied (the incumbent enters, the candidate is passed
// and overshoots by `pivot·(best_ratio − ratio)`); `above` how far over (the candidate enters,
// the incumbent is passed and overshoots by `best_pivot·(ratio − best_ratio)`). The carry's band
// was the relative `feas·(1 + best_ratio)` on the ratio axis on both sides, which on the
// reduced-cost axis is `feas·(1 + ratio)·|α|` — past the dual tolerance by orders of magnitude
// whenever the ratio or the pivot is large, so the test itself *manufactured* dual
// infeasibilities the repairs then had to flip or force out (traininstance2's node: 1484
// recompute flips and 924 zero-step entries in 2294 pivots). Each window is now capped at
// `feas / <pivot of the one that would overshoot>`, so the passed candidate crosses its sign by
// at most `feas` (the same `Td`-bounded tie-group idea from HiGHS's own long-step ratio test, in our tie form).
#[cfg(test)]
#[inline(always)]
fn dual_tie_windows(
    best_ratio: f64,
    best_pivot: f64,
    pivot: f64,
    feas: f64,
    margin: f64,
    best_margin: f64,
) -> (f64, f64) {
    let band = feas * (1.0 + best_ratio);
    (band.min(margin / pivot), band.min(best_margin / best_pivot))
}

/// Whether a candidate `(ratio, pivot, margin)` displaces the incumbent
/// `(best_ratio, best_pivot, best_margin)` in the dual ratio test: exactly
/// `ratio < best_ratio − below || (prefer_pivot && ratio ≤ best_ratio + above && pivot > best_pivot)`
/// with `(below, above)` the [`dual_tie_windows`], evaluated so that a window's division runs
/// only when the comparison could go either way. Both windows lie in `[0, band]`
/// (`band = feas·(1 + best_ratio)`, every ratio is non-negative and every margin too), and a
/// rounded subtraction or addition is monotone in its operand, so a candidate below
/// `best_ratio − band` passes the first test whatever `below` is, one at or above `best_ratio`
/// fails it, and the second test is settled the same way by `best_ratio` and
/// `best_ratio + band`. The answer is the full expression's, bit for bit; most candidates are
/// decided without the two divisions.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dual_tie_take(
    ratio: f64,
    pivot: f64,
    margin: f64,
    best_ratio: f64,
    best_pivot: f64,
    best_margin: f64,
    feas: f64,
    prefer_pivot: bool,
) -> bool {
    let band = feas * (1.0 + best_ratio);
    let below_wins = if ratio < best_ratio - band {
        true
    } else if ratio >= best_ratio {
        false
    } else {
        ratio < best_ratio - band.min(margin / pivot)
    };
    below_wins
        || (prefer_pivot
            && pivot > best_pivot
            && if ratio <= best_ratio {
                true
            } else if ratio > best_ratio + band {
                false
            } else {
                ratio <= best_ratio + band.min(best_margin / best_pivot)
            })
}

/// One dual-ratio-test candidate evaluation — shared verbatim by the dense sweep and the support
/// walk in [`Solver::dual_ratio_test`], so the two paths cannot drift apart. A free function (not a
/// closure) and `#[inline(always)]`: the dense sweep runs it `ntot` times per pivot, and a
/// non-inlined call there measurably slows dense-ρ models for zero benefit.
// One dual-ratio-test candidate evaluation — shared verbatim by the dense sweep and the
// support walk in [`Solver::dual_ratio_test`], so the two paths cannot drift apart. A free
// function (not a closure) and `#[inline(always)]`: the dense sweep runs it `ntot` times per
// pivot, and a non-inlined call there measurably taxed the dense-ρ instances (degen3/25fv47
// ABBA cluster, ~+2%) for zero benefit.
#[inline(always)]
#[allow(clippy::too_many_arguments)] // the flattened captures of the former closure
fn dual_consider_entering(
    status: &[VarStatus],
    lo: &[f64],
    hi: &[f64],
    d: &[f64],
    feas: f64,
    pivot_tol: f64,
    dual_tol: f64,
    s: f64,
    bland: bool,
    j: usize,
    a: f64,
    // the dual ratio test's `screens_fixed` capability, read once per ratio test by the caller.
    screen_fixed: bool,
    crossing_cap: bool,
    clamps: &mut u64,
    best: &mut Option<(usize, f64, f64, f64)>,
) {
    let VarStatus::Nonbasic(at) = status[j] else {
        return; // only nonbasic columns can enter
    };
    if a.abs() <= pivot_tol {
        return; // below the pivot tolerance: cannot bound the step (near-singular guard, `Ta`)
    }
    // movability screen — the same predicate as the BFRT collect closure, applied here so the
    // whole form is carried over rather than only the path the census measured. A fixed variable cannot
    // move, so no sign condition on its reduced cost holds it, and the ratio it would contribute is
    // a wall that is not there. `screen_fixed` is fixed for the solve, so the branch is predicted.
    if screen_fixed && lo[j] == hi[j] {
        return;
    }
    let sa = s * a;
    // Eligibility by the side `j` sits at (see `dual_ratio_test`'s doc): the dual motion must push
    // d̄_j toward 0, not away. A free nonbasic is always eligible (its d̄ is already 0).
    let eligible = match at {
        NonbasicAt::Lower => sa < 0.0,
        NonbasicAt::Upper => sa > 0.0,
        NonbasicAt::Zero => true,
    };
    if !eligible {
        return;
    }
    let ratio = dual_breakpoint_ratio(at, d[j], sa, dual_tol);
    let pivot = a.abs();
    let margin = dual_crossing_margin(dual_sign_distance(at, d[j]), feas, crossing_cap, clamps);
    let take = match *best {
        None => true,
        Some((_, best_ratio, best_pivot, best_margin)) => {
            // Strictly smaller ratio always wins. On a tie: Bland keeps the lower-index
            // candidate (the incumbent, since `j` ascends) for termination; otherwise prefer the
            // larger pivot for numerical stability. The tie window is the relative band capped so
            // that whichever candidate does NOT enter crosses its sign by at most `feas` on the
            // reduced-cost axis (`dual_tie_windows`).
            dual_tie_take(
                ratio,
                pivot,
                margin,
                best_ratio,
                best_pivot,
                best_margin,
                feas,
                !bland,
            )
        }
    };
    if take {
        *best = Some((j, ratio, pivot, margin));
    }
}

/// Outcome of the phase-2 primal ratio test.
enum RatioOutcome {
    /// The entering variable can improve without bound.
    Unbounded,
    /// Step length `t` with an optional leaving variable (`None` = bound flip).
    Step {
        t: f64,
        leave: Option<(usize, f64, NonbasicAt)>,
    },
}

/// A [`BasisColumns`] view over the driver's column store and basis map, handed to the
/// factorization on (re)factorize so it can read the current basic columns of `[A | −I]` without
/// the driver copying the matrix.
struct BasisView<'a> {
    cols: &'a ColCsc,
    basis: &'a [usize],
}

impl BasisColumns for BasisView<'_> {
    fn len(&self) -> usize {
        self.basis.len()
    }

    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        let (rows, vals) = self.cols.col(self.basis[i]);
        for (&row, &val) in rows.iter().zip(vals) {
            f(row as usize, val);
        }
    }

    fn column_slices(&self, i: usize) -> Option<(&[u32], &[f64])> {
        Some(self.cols.col(self.basis[i]))
    }
}

#[cfg(test)]
mod positive_edge_buffer_tests {
    //! **`positive_edge_agg` reused-scratch hygiene (the hoist guard).**
    //!
    //! hoisted the per-refresh `vec![0.0; m]` aggregation scratch into a reused owned field
    //! `positive_edge_agg`, cleared (`iter_mut … *v = 0.0`) and refilled each refresh instead of
    //! reallocated. Its correctness is the invariant that **`positive_edge_refresh`'s output depends only
    //! on the basis + reduced costs at refresh time, never on what the scratch held from a prior
    //! refresh** — a correct clear makes the incoming buffer content irrelevant. An end-to-end
    //! same-optimum test does **not** catch a broken clear (proven by mutation: the buffer feeds the
    //! compatibility partition → which leaving row CHUZR picks → a *different optimal vertex* but the
    //! *same objective*, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). So this guards the invariant at the unit level: build a small
    //! armed `Solver`, run a refresh, **poison** the scratch with garbage, run the refresh again from the
    //! identical basis/costs, and assert the partition + `wDual` are **bit-identical**. With a correct
    //! clear the poison is erased; with a partial/absent clear it leaks into `A_D·ρ` and the second
    //! refresh diverges — exactly the regression this exists to catch. `#[cfg(test)]` so it compiles out
    //! of release entirely (zero production surface — the racing-solver instrumentation bar).

    use super::*;
    use crate::lp::dual_phase1::BoundFlipPhase1;
    use crate::lp::dual_ratio_test::DualBfrtRatio;

    /// A tiny dual-feasible-ish LP (2 rows, 3 structural cols) — enough that the dual-degenerate set `D`
    /// is non-empty after we pin reduced costs, so the refresh does real aggregation + FTRAN.
    fn tiny_lp() -> Model {
        // min x0+x1+x2  s.t.  x0+x1 ≤ 4 ,  x1+x2 ≤ 3 ,  x ≥ 0  (CSC: col j → its row entries).
        Model {
            name: "pe-buf-577".into(),
            sense: Sense::Minimize,
            obj: vec![1.0, 1.0, 1.0],
            obj_offset: 0.0,
            col_ptr: vec![0, 1, 3, 4],
            row_idx: vec![0, 0, 1, 1],
            val: vec![1.0, 1.0, 1.0, 1.0],
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![f64::INFINITY; 3],
            row_lower: vec![f64::NEG_INFINITY; 2],
            row_upper: vec![4.0, 3.0],
            col_type: Vec::new(),
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["c0".into(), "c1".into()],
        }
    }

    /// Build an armed (dual + positive-edge) `Solver` with a factorized all-logical basis, and pin the
    /// structural reduced costs into the dual-degenerate band so `D` is non-empty (the refresh aggregates
    /// them). Returns a solver on which `positive_edge_refresh()` does real work.
    fn armed_solver_at_refreshable_state(lp: &Model) -> Solver<'_> {
        let opts = Box::leak(Box::new(Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                positive_edge: PositiveEdgeConfig {
                    enabled: true,
                    psi: Some(0.5),
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        }));
        let mut s = Solver::new(
            lp,
            opts,
            Box::new(SparseLu::new(lp.num_rows())),
            Box::new(Devex::new()),
            Box::new(ratio_test::Standard),
            Box::new(Serial),
            DualCaps::of::<DualBfrtRatio, BoundFlipPhase1>(NativePricer::SteepestEdge).into(),
        );
        // Factorize the all-logical B = −I (never singular) so the refresh's FTRAN is valid.
        s.refactorize_basis();
        assert!(
            !s.core.singular_basis,
            "all-logical basis must be nonsingular"
        );
        // Put the structural columns into the dual-degenerate set D = {nonbasic j : |d̄_j| ≤ eps}: they
        // are already Nonbasic(Lower) from `new`; pin their reduced cost to exactly 0 so they qualify.
        for j in 0..lp.num_cols() {
            s.dual.dual_d[j] = 0.0;
        }
        s
    }

    /// **The guard.** A refresh after the scratch has been poisoned must produce the **bit-identical**
    /// partition + `wDual` as a refresh from a clean scratch — proving `positive_edge_refresh` fully
    /// clears the reused buffer (the invariant). A broken clear lets the poison leak into `A_D·ρ`
    /// and the second result diverges; this test then fails (verified by mutation: skipping the clear
    /// turns it red).
    #[test]
    fn refresh_is_invariant_to_poisoned_agg_scratch() {
        let lp = tiny_lp();
        let mut s = armed_solver_at_refreshable_state(&lp);

        // Clean refresh → reference partition + wDual.
        s.positive_edge_refresh();
        let ref_compatible = s.dual.positive_edge_compatible.clone();
        let ref_w = s.dual.positive_edge_w.clone();

        // Sanity: the refresh did real work — D non-empty means wDual is not the trivial zero vector, so
        // this test is not vacuous (a no-op refresh would make the invariant trivially hold).
        assert!(
            ref_w.iter().any(|v| *v != 0.0),
            "refresh produced an all-zero wDual — D was empty, the test would be vacuous; \
             adjust the fixture so the dual-degenerate set is non-empty"
        );

        // Poison the reused scratch with garbage that a correct clear MUST erase.
        s.dual.positive_edge_agg.iter_mut().for_each(|v| *v = 1e9);

        // Refresh again from the identical basis + costs. Output must be bit-identical to the clean run.
        s.positive_edge_refresh();
        assert_eq!(
            s.dual.positive_edge_compatible, ref_compatible,
            "positive_edge_refresh leaked stale scratch state into the compatibility partition — the \
             reused `positive_edge_agg` buffer is not fully cleared each refresh"
        );
        assert_eq!(
            s.dual.positive_edge_w, ref_w,
            "positive_edge_refresh leaked stale scratch state into wDual — the reused `positive_edge_agg` \
             buffer is not fully cleared each refresh"
        );
    }
}

#[cfg(test)]
mod dual_breakpoint_tests {
    //! **A wrong-signed reduced cost is a ZERO breakpoint, never a reflected one.** The dual ratio
    //! test's breakpoint for an eligible candidate is the signed distance of `d̄_j` to its sign
    //! boundary over `|s·α_pj|`. Taking `|d̄_j / s·α_pj|` would read a dual-infeasible candidate
    //! (sign already wrong) as a feasible one the same distance on the other side, and a step
    //! passing it would double the infeasibility. These pin the mechanism: right-signed candidates
    //! keep their ratio bit-for-bit, wrong-signed ones block at once, a free nonbasic keeps
    //! `|d̄_j|`.
    // **A wrong-signed reduced cost is a ZERO breakpoint, never a reflected one.** The
    // dual ratio test's breakpoint for an eligible candidate is the signed distance of `d̄_j` to
    // its sign boundary over `|s·α_pj|`. The carry took `|d̄_j / s·α_pj|`, which read a
    // dual-infeasible candidate (sign already wrong) as a feasible one the same distance on the
    // other side; a step passing it doubled the infeasibility, and on dano3mip's presolved shape
    // that amplified 1e-7 seeds to 0.17 across thousands of columns. These pin the mechanism:
    // right-signed candidates keep their ratio bit-for-bit, wrong-signed ones block at once, a
    // free nonbasic keeps `|d̄_j|`.

    use super::*;

    const TOL: f64 = 1e-7;

    #[test]
    fn right_signed_candidates_keep_the_carry_ratio() {
        // Lower wants d̄ ≥ 0: a positive d̄ over |s·α| = 2 reads 3/2, whatever the sign of s·α.
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Lower, 3.0, -2.0, TOL),
            1.5
        );
        assert_eq!(dual_breakpoint_ratio(NonbasicAt::Lower, 3.0, 2.0, TOL), 1.5);
        // Upper wants d̄ ≤ 0: a negative d̄ reads the same magnitude.
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Upper, -3.0, 2.0, TOL),
            1.5
        );
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Upper, -3.0, -2.0, TOL),
            1.5
        );
        // Exactly on the boundary is a zero breakpoint on both sides.
        assert_eq!(dual_breakpoint_ratio(NonbasicAt::Lower, 0.0, 2.0, TOL), 0.0);
        assert_eq!(dual_breakpoint_ratio(NonbasicAt::Upper, 0.0, 2.0, TOL), 0.0);
    }

    #[test]
    fn wrong_signed_candidates_block_at_zero() {
        // The mechanism: a dual-infeasible candidate (wrong-signed beyond the tolerance)
        // has already crossed its boundary. The carry reflected it to 1.5 (so a step of up to 1.5
        // could pass it and double the infeasibility); the breakpoint must be 0 — it blocks the
        // step and enters first.
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Lower, -3.0, -2.0, TOL),
            0.0
        );
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Lower, -1e-6, 2.0, TOL),
            0.0
        );
        assert_eq!(dual_breakpoint_ratio(NonbasicAt::Upper, 3.0, 2.0, TOL), 0.0);
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Upper, 1e-6, -2.0, TOL),
            0.0
        );
        // Exactly at the tolerance is still inside it (HiGHS: `< Td` is not an infeasibility).
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Lower, -TOL, 2.0, TOL),
            TOL / 2.0
        );
    }

    #[test]
    fn a_wrong_sign_inside_the_tolerance_keeps_the_reflected_breakpoint() {
        // Not an infeasibility: a tolerance-level overshoot (the BFRT band's own making) is priced
        // like a candidate the same small distance on the feasible side — never forced first.
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Lower, -1e-9, 2.0, TOL),
            5e-10
        );
        assert_eq!(
            dual_breakpoint_ratio(NonbasicAt::Upper, 1e-9, -2.0, TOL),
            5e-10
        );
        // `-0.0` is a zero breakpoint either way.
        assert!(dual_breakpoint_ratio(NonbasicAt::Lower, -0.0, 2.0, TOL) == 0.0);
    }

    #[test]
    fn a_free_nonbasic_keeps_the_magnitude() {
        // A free nonbasic's sign condition is d̄ = 0, reachable from either side — it is eligible
        // in both directions and its breakpoint is |d̄| / |s·α| as before.
        assert_eq!(dual_breakpoint_ratio(NonbasicAt::Zero, -3.0, 2.0, TOL), 1.5);
        assert_eq!(dual_breakpoint_ratio(NonbasicAt::Zero, 3.0, -2.0, TOL), 1.5);
    }
}

#[cfg(test)]
mod chuzr_sweep_taboo_tests {
    //! **The maintained CHUZR sweep's hoisted taboo test, pinned at the mechanism.** The
    //! maintained sweep tests the taboo masks on its winner only; when the winner is masked it
    //! must fall back to the per-row-checked scan and pick what the gather carry picks. An
    //! end-to-end gate cannot reach this deterministically (taboo rows come from a failed Farkas
    //! proof or a live cycle), so this drives the masks by hand on a solver whose all-logical
    //! basis leaves three rows infeasible, and asserts the pick, its bits, and the rescan counter
    //! against the gather scan on the same state. `#[cfg(test)]` — zero production surface.

    use super::*;
    use crate::lp::dual_phase1::BoundFlipPhase1;
    use crate::lp::dual_ratio_test::DualBfrtRatio;

    /// min x0+x1+x2 s.t. x0+x1 ≥ 1, x1+x2 ≥ 2, x0+x2 ≥ 3, x ≥ 0. At the all-logical basis every
    /// row activity is 0, so all three rows are below their lower bounds by 1, 2 and 3 — three
    /// candidates with distinct scores, so "the next best" is well defined.
    fn three_infeasible_rows() -> Model {
        Model {
            name: "chuzr-sweep-taboo".into(),
            sense: Sense::Minimize,
            obj: vec![1.0, 1.0, 1.0],
            obj_offset: 0.0,
            col_ptr: vec![0, 2, 4, 6],
            row_idx: vec![0, 2, 0, 1, 1, 2],
            val: vec![1.0; 6],
            col_lower: vec![0.0; 3],
            col_upper: vec![f64::INFINITY; 3],
            row_lower: vec![1.0, 2.0, 3.0],
            row_upper: vec![f64::INFINITY; 3],
            col_type: Vec::new(),
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["c0".into(), "c1".into(), "c2".into()],
        }
    }

    fn solver_at_the_all_logical_basis(lp: &Model, sweep: ChuzrSweep) -> Solver<'_> {
        let opts = Box::leak(Box::new(Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            presolve: PresolveMode::Off,
            slipstream_by_size: false,
            row_choice_sweep: sweep,
            ..Options::default()
        }));
        let mut s = Solver::new(
            lp,
            opts,
            Box::new(SparseLu::new(lp.num_rows())),
            Box::new(Devex::new()),
            Box::new(ratio_test::Standard),
            Box::new(Serial),
            DualCaps::of::<DualBfrtRatio, BoundFlipPhase1>(NativePricer::SteepestEdge).into(),
        );
        s.core.init_nonbasic_at_bounds();
        s.refactorize_basis();
        assert!(
            !s.core.singular_basis,
            "the all-logical basis is nonsingular"
        );
        s.core.recompute_basic_values();
        s
    }

    fn pick(s: &mut Solver<'_>) -> (usize, NonbasicAt, u64, bool) {
        let (i, at, delta, pe) = s.dual_choose_leaving().expect("three rows are infeasible");
        (i, at, delta.to_bits(), pe)
    }

    #[test]
    fn a_masked_winner_falls_back_to_the_checked_scan_and_matches_the_gather_pick() {
        let lp = three_infeasible_rows();
        let mut maintained = solver_at_the_all_logical_basis(&lp, ChuzrSweep::Maintained);
        let mut gather = solver_at_the_all_logical_basis(&lp, ChuzrSweep::Gather);

        // Unmasked: the hoisted test passes its winner straight through — no rescan.
        let first_m = pick(&mut maintained);
        let first_g = pick(&mut gather);
        assert_eq!(
            first_m, first_g,
            "unmasked pick diverged from the gather scan"
        );
        assert_eq!(
            first_m.0, 2,
            "row 2 (violation 3) is the worst under unit weights"
        );
        assert_eq!(maintained.dual.chuzr_maintained_scans, 1);
        assert_eq!(maintained.dual.chuzr_taboo_rescans, 0);
        assert_eq!(gather.dual.chuzr_maintained_scans, 0);

        // Taboo the winner (a failed Farkas proof would): the tight loop still ranks it first,
        // the hoisted test must reject it and the fall-back must pick what the carry picks.
        maintained.dual.dual_taboo_rows[first_m.0] = true;
        gather.dual.dual_taboo_rows[first_g.0] = true;
        let second_m = pick(&mut maintained);
        let second_g = pick(&mut gather);
        assert_eq!(
            second_m, second_g,
            "masked-winner pick diverged from the gather scan"
        );
        assert_ne!(second_m.0, first_m.0, "the tabooed row was re-picked");
        assert_eq!(second_m.0, 1, "row 1 (violation 2) is the next best");
        assert_eq!(
            maintained.dual.chuzr_taboo_rescans, 1,
            "the hoisted test did not fire"
        );
        assert_eq!(maintained.dual.chuzr_maintained_scans, 2);

        // The cycle-taboo mask is the other masked source: mask the new winner too, and the
        // rescan must land on the last unmasked row.
        maintained.dual.dual_cycle_taboo = vec![false; lp.num_rows()];
        maintained.dual.dual_cycle_taboo[second_m.0] = true;
        gather.dual.dual_cycle_taboo = vec![false; lp.num_rows()];
        gather.dual.dual_cycle_taboo[second_g.0] = true;
        let third_m = pick(&mut maintained);
        let third_g = pick(&mut gather);
        assert_eq!(
            third_m, third_g,
            "cycle-masked pick diverged from the gather scan"
        );
        assert_eq!(
            third_m.0, 0,
            "row 0 (violation 1) is the last unmasked candidate"
        );
        assert_eq!(maintained.dual.chuzr_taboo_rescans, 2);

        // Every candidate masked: both scans find nothing.
        maintained.dual.dual_taboo_rows[0] = true;
        gather.dual.dual_taboo_rows[0] = true;
        assert!(maintained.dual_choose_leaving().is_none());
        assert!(gather.dual_choose_leaving().is_none());
        assert_eq!(maintained.dual.chuzr_taboo_rescans, 3);
    }
}

#[cfg(test)]
mod recompute_perturbation_tests {
    //! **The recompute-time correction's declined-perturbation repair, pinned at the
    //! mechanism.** When the near-optimal gate declined the cost perturbation at phase-2 entry
    //! and a from-scratch recompute then finds wrong-signed nonbasics, the correction must apply
    //! the perturbation — not flip the boxed ones. The end-to-end shape (a dual-degenerate warm
    //! re-solve whose tie groups leave thousands of columns a hair past their sign by the next
    //! refactorize, and whose mass flip then blows the primal point up) needs a 16k-row big-M
    //! node LP to reproduce, so this drives the state by hand: a solver at its all-logical
    //! basis with maintained duals injected a hair wrong-signed on boxed nonbasics, the decline
    //! flag set, and the correction asked to repair. `#[cfg(test)]` — zero production surface.

    use super::*;
    use crate::lp::dual_phase1::BoundFlipPhase1;
    use crate::lp::dual_ratio_test::DualBfrtRatio;

    /// min x2 s.t. x0 + x1 ≤ 4, x1 + x2 ≤ 4, 0 ≤ x ≤ 1. Two zero-cost boxed columns (the
    /// dual-degenerate population), one costed column so the perturbation has a base to scale
    /// from (a zero-cost model has nothing to perturb). At the all-logical basis every column
    /// is nonbasic at its lower bound with `d̄ = c`.
    fn boxed_degenerate() -> Model {
        Model {
            name: "recompute-perturbation".into(),
            sense: Sense::Minimize,
            obj: vec![0.0, 0.0, 1.0],
            obj_offset: 0.0,
            col_ptr: vec![0, 1, 3, 4],
            row_idx: vec![0, 0, 1, 1],
            val: vec![1.0; 4],
            col_lower: vec![0.0; 3],
            col_upper: vec![1.0; 3],
            row_lower: vec![f64::NEG_INFINITY; 2],
            row_upper: vec![4.0, 4.0],
            col_type: Vec::new(),
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["c0".into(), "c1".into()],
        }
    }

    fn solver_at_the_all_logical_basis(lp: &Model) -> Solver<'_> {
        let opts = Box::leak(Box::new(Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            presolve: PresolveMode::Off,
            ..Options::default()
        }));
        let mut s = Solver::new(
            lp,
            opts,
            Box::new(SparseLu::new(lp.num_rows())),
            Box::new(Devex::new()),
            Box::new(ratio_test::Standard),
            Box::new(Serial),
            DualCaps::of::<DualBfrtRatio, BoundFlipPhase1>(NativePricer::SteepestEdge).into(),
        );
        s.core.init_nonbasic_at_bounds();
        s.refactorize_basis();
        assert!(!s.core.singular_basis);
        s.core.recompute_basic_values();
        s.recompute_dual_reduced_costs();
        s
    }

    /// A hair past the sign on both zero-cost boxed columns — the overshoot the ratio test's tie
    /// groups leave, twice the optimality tolerance so the correction must act.
    fn inject_wrong_signs(s: &mut Solver<'_>) {
        let opt = s.core.opts.optimality_tol;
        for k in [0, 1] {
            assert!(matches!(
                s.core.status[k],
                VarStatus::Nonbasic(NonbasicAt::Lower)
            ));
            s.dual.dual_d[k] = -2.0 * opt;
        }
    }

    #[test]
    fn a_declined_perturbation_is_applied_instead_of_flipping_the_wrong_signed_boxed_columns() {
        let lp = boxed_degenerate();
        let mut s = solver_at_the_all_logical_basis(&lp);
        inject_wrong_signs(&mut s);
        s.dual.perturb_declined = true;

        let moved = s.dual_correct_infeasibilities_at_recompute();

        assert!(!moved, "no nonbasic value moved — nothing was flipped");
        assert_eq!(
            s.dual.recompute_perturbations, 1,
            "the perturbation fired once"
        );
        assert_eq!(
            s.dual.recompute_dual_flips, 0,
            "no boxed column was flipped"
        );
        assert!(
            !s.dual.absorb_armed,
            "no flip, no storm: the absorption's gate stays down"
        );
        assert_eq!(s.dual.absorb_armed_at, None);
        assert!(!s.dual.perturb_declined, "the decline is spent");
        assert!(
            !s.dual.perturb.is_empty(),
            "the perturbation record is live"
        );
        for k in [0, 1] {
            assert!(
                matches!(s.core.status[k], VarStatus::Nonbasic(NonbasicAt::Lower)),
                "x{k} keeps its seat"
            );
            assert!(
                s.dual.dual_d[k] > 0.0,
                "x{k}'s reduced cost is repriced feasible at the perturbed cost: {}",
                s.dual.dual_d[k]
            );
        }
        assert!(
            s.dual.dual_d_valid,
            "the reprice left the maintained duals valid"
        );
    }

    #[test]
    fn without_a_decline_the_correction_flips_as_before() {
        let lp = boxed_degenerate();
        let mut s = solver_at_the_all_logical_basis(&lp);
        inject_wrong_signs(&mut s);
        assert!(!s.dual.perturb_declined);

        let moved = s.dual_correct_infeasibilities_at_recompute();

        assert!(moved, "the flips moved nonbasic values");
        assert_eq!(s.dual.recompute_dual_flips, 2);
        assert_eq!(s.dual.recompute_perturbations, 0);
        // Two flips against zero pivots since the last recompute is the storm signature: the
        // absorption's gate latches here, at this pivot.
        assert!(
            s.dual.absorb_armed,
            "flips > pivots since the last recompute arms the gate"
        );
        assert_eq!(s.dual.absorb_armed_at, Some(s.core.iters));
        for k in [0, 1] {
            assert!(matches!(
                s.core.status[k],
                VarStatus::Nonbasic(NonbasicAt::Upper)
            ));
        }
    }

    #[test]
    fn a_declined_perturbation_stays_declined_while_the_duals_are_clean() {
        let lp = boxed_degenerate();
        let mut s = solver_at_the_all_logical_basis(&lp);
        s.dual.perturb_declined = true;

        let moved = s.dual_correct_infeasibilities_at_recompute();

        assert!(!moved);
        assert_eq!(
            s.dual.recompute_perturbations, 0,
            "nothing to repair, nothing applied"
        );
        assert!(
            s.dual.perturb_declined,
            "the decline stands until the duals say otherwise"
        );
        assert!(s.dual.perturb.is_empty());
    }
}

#[cfg(test)]
mod ftran_residual_scale_tests {
    //! **The drift check reads the FTRAN residual past its rounding floor.** An exact solve leaves
    //! row `i` of `B·col − a_q` a residual of the order of machine epsilon times that row's terms;
    //! read absolutely against `1e-7`, a row whose products reach `1e12` passes the bar on rounding
    //! alone, and the rebuild it triggers leaves the same rounding behind. Read past `γ_k` times the
    //! row's terms, the same exact solve reads nothing, while a column that has really drifted still
    //! passes the bar — on large terms, and on terms of order ten, where dividing the residual by
    //! its terms would have scaled a real miss below the bar.

    use super::*;
    use crate::lp::dual_phase1::CostShiftPhase1;
    use crate::lp::dual_ratio_test::DualTextbookRatio;

    /// `M` rows and `M + 1` structurals, dense, with coefficients in `[0.5, 5)` drawn from a fixed
    /// seed and row `i` multiplied by `10^(i mod 13)`: the first `M` structurals are the basis, the
    /// last enters. Rows of order `1e12` round their products at about `1e-4`.
    const M: usize = 20;

    fn large_row_lp() -> Model {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = M + 1;
        let (mut col_ptr, mut row_idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for _ in 0..n {
            for i in 0..M {
                row_idx.push(i);
                val.push((0.5 + 4.5 * next()) * 10f64.powi((i % 13) as i32));
            }
            col_ptr.push(row_idx.len());
        }
        Model {
            name: "ftran-residual-scale".into(),
            sense: Sense::Minimize,
            obj: vec![1.0; n],
            obj_offset: 0.0,
            col_ptr,
            row_idx,
            val,
            col_lower: vec![0.0; n],
            col_upper: vec![f64::INFINITY; n],
            row_lower: vec![f64::NEG_INFINITY; M],
            row_upper: vec![1.0; M],
            col_type: Vec::new(),
            col_names: (0..n).map(|j| format!("x{j}")).collect(),
            row_names: (0..M).map(|i| format!("r{i}")).collect(),
        }
    }

    /// A solver on `large_row_lp` with the first `M` structurals basic and factorized.
    fn structural_basis(lp: &Model) -> Solver<'_> {
        let opts = Box::leak(Box::new(Options {
            driver: Driver::Primal,
            presolve: PresolveMode::Off,
            scale: false,
            ..Options::default()
        }));
        let mut s = Solver::new(
            lp,
            opts,
            Box::new(SparseLu::new(lp.num_rows())),
            Box::new(Devex::new()),
            Box::new(ratio_test::Standard),
            Box::new(Serial),
            DualCaps::of::<DualTextbookRatio, CostShiftPhase1>(NativePricer::Dantzig).into(),
        );
        s.core.basis = (0..M).collect();
        for k in 0..s.core.ntot {
            s.core.status[k] = if k < M {
                VarStatus::Basic
            } else {
                VarStatus::Nonbasic(NonbasicAt::Lower)
            };
        }
        s.refactorize_basis();
        assert!(
            !s.core.singular_basis,
            "the first M structurals form a basis"
        );
        s
    }

    /// `max_i |(B·col − a_q)_i|` — the residual the check read before.
    fn absolute_residual(s: &Solver<'_>, q: usize, col: &[f64]) -> f64 {
        let mut bx = vec![0.0; s.core.m];
        for (i, &ci) in col.iter().enumerate() {
            let (rows, vals) = s.core.col_csc.col(s.core.basis[i]);
            for (&row, &val) in rows.iter().zip(vals) {
                bx[row as usize] += val * ci;
            }
        }
        let (rows, vals) = s.core.col_csc.col(q);
        for (&row, &val) in rows.iter().zip(vals) {
            bx[row as usize] -= val;
        }
        bx.iter().fold(0.0_f64, |a, &v| a.max(v.abs()))
    }

    #[test]
    fn an_exact_solve_on_large_terms_reads_below_the_bar() {
        let lp = large_row_lp();
        let mut s = structural_basis(&lp);
        let col = s.core.ftran_col(M);
        // non-vacuity: the absolute residual of this exact solve is past the bar, so a check that
        // read it absolutely would rebuild here.
        let absolute = absolute_residual(&s, M, &col);
        assert!(
            absolute > REFACTOR_RESIDUAL_TOL,
            "the fixture's exact solve must round past 1e-7 absolutely (read {absolute:e}); the \
             terms are not large enough to show the case"
        );
        let past_floor = s.core.ftran_residual(M, &col);
        assert!(
            past_floor <= 1e-14,
            "an exact solve reads {past_floor:e} past its rounding floor — rounding, not drift"
        );
    }

    #[test]
    fn a_drifted_column_still_reads_past_the_bar() {
        let lp = large_row_lp();
        let mut s = structural_basis(&lp);
        let mut col = s.core.ftran_col(M);
        // a relative error of 1e-5 in one entry: drift a stale eta chain can carry.
        col[1] *= 1.0 + 1e-5;
        let past_floor = s.core.ftran_residual(M, &col);
        assert!(
            past_floor > REFACTOR_RESIDUAL_TOL,
            "a column off by 1e-5 relative reads {past_floor:e} — the check would miss real drift"
        );
    }

    /// The same fixture without the row scaling: every coefficient in `[0.5, 5)`.
    fn unit_row_lp() -> Model {
        let mut lp = large_row_lp();
        for (k, v) in lp.val.iter_mut().enumerate() {
            *v /= 10f64.powi((lp.row_idx[k] % 13) as i32);
        }
        lp
    }

    #[test]
    fn a_small_miss_on_terms_of_order_ten_reads_past_the_bar() {
        let lp = unit_row_lp();
        let mut s = structural_basis(&lp);
        let mut col = s.core.ftran_col(M);
        // an absolute error of 5e-7 in one entry: about the size of the miss a drifted chain left on a
        // dense 0/1 node LP, where the carry's absolute read rebuilt and a read divided by the
        // row's terms did not.
        col[1] += 5e-7;
        let absolute = absolute_residual(&s, M, &col);
        // non-vacuity: divided by `1 +` its terms, this miss reads under the bar — the case the
        // floor exists to keep.
        let mut divided = 0.0_f64;
        for i in 0..M {
            let mut r = -lp.val[M * M + i];
            let mut t = lp.val[M * M + i].abs();
            for (j, &cj) in col.iter().enumerate() {
                let p = lp.val[j * M + i] * cj;
                r += p;
                t += p.abs();
            }
            divided = divided.max(r.abs() / (1.0 + t));
        }
        assert!(
            absolute > REFACTOR_RESIDUAL_TOL && divided <= REFACTOR_RESIDUAL_TOL,
            "the fixture must miss by more than 1e-7 absolutely (read {absolute:e}) and by less \
             relative to its terms (read {divided:e})"
        );
        let past_floor = s.core.ftran_residual(M, &col);
        assert!(
            past_floor > REFACTOR_RESIDUAL_TOL,
            "a miss of {absolute:e} on terms of order ten reads {past_floor:e} past the floor — \
             the check would leave a drifted column unrebuilt"
        );
    }
}

#[cfg(test)]
mod dual_tie_take_tests {
    use super::{dual_tie_take, dual_tie_windows};

    /// The lazily evaluated tie test answers exactly what the full expression over both windows
    /// does, over ratios and pivots spanning the band's edges, zero and tolerance-sized margins,
    /// and both settings of the pivot preference.
    #[test]
    fn the_lazy_tie_test_is_the_full_expression() {
        let feas = 1e-7_f64;
        let ratios = [
            0.0,
            1e-300,
            1e-12,
            1e-9,
            1e-7,
            0.5,
            1.0,
            1.0 + 1e-7,
            2.0,
            1e6,
            1e300,
        ];
        let pivots = [1e-9, 1e-7, 1e-3, 0.5, 1.0, 2.0, 1e3, 1e9];
        let margins = [0.0, 1e-12, feas * 0.5, feas];
        let nudges = [0.0, -1.0, 1.0, -0.5, 0.5, -2.0, 2.0];
        let mut checked = 0u64;
        for &best_ratio in &ratios {
            let band = feas * (1.0 + best_ratio);
            for &nudge in &nudges {
                // candidates around both edges of each window and at the incumbent itself
                for ratio in [best_ratio + nudge * band, best_ratio + nudge * f64::EPSILON] {
                    let ratio = ratio.max(0.0);
                    for &pivot in &pivots {
                        for &best_pivot in &pivots {
                            for &margin in &margins {
                                for &best_margin in &margins {
                                    for prefer in [false, true] {
                                        let (below, above) = dual_tie_windows(
                                            best_ratio,
                                            best_pivot,
                                            pivot,
                                            feas,
                                            margin,
                                            best_margin,
                                        );
                                        let full = ratio < best_ratio - below
                                            || (prefer
                                                && ratio <= best_ratio + above
                                                && pivot > best_pivot);
                                        let lazy = dual_tie_take(
                                            ratio,
                                            pivot,
                                            margin,
                                            best_ratio,
                                            best_pivot,
                                            best_margin,
                                            feas,
                                            prefer,
                                        );
                                        assert_eq!(
                                            lazy, full,
                                            "ratio {ratio:e} pivot {pivot:e} margin {margin:e} \
                                             vs {best_ratio:e} {best_pivot:e} {best_margin:e} \
                                             prefer {prefer}"
                                        );
                                        checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100_000);
    }
}

#[cfg(test)]
mod phase1_handoff_tests {
    use super::*;
    use crate::model::ModelBuilder;

    /// min x + y  s.t.  x + y ≥ 1,  0 ≤ x, y ≤ 10 — optimum 1.
    fn small() -> Model {
        let mut b = ModelBuilder::new().named("PHASE1_HANDOFF");
        let x = b.add_var("x", 1.0, 0.0, 10.0);
        let y = b.add_var("y", 1.0, 0.0, 10.0);
        b.add_constraint("cover", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        b.build().expect("the model is valid")
    }

    fn handed(iters: u64) -> Solution {
        let mut primal = Solution::structurally_infeasible();
        primal.status = Status::IterationLimit;
        primal.iters = iters;
        primal.phase1_dual_handoff = true;
        primal
    }

    /// The dual driver decides the model a primal phase 1 handed over, and the result counts the
    /// primal's pivots and says it was handed over.
    #[test]
    fn the_dual_driver_decides_a_handed_over_solve() {
        let lp = small();
        let opts = Options {
            driver: Driver::Primal,
            ..Options::default()
        };
        let sol = dual_after_primal_phase1(&lp, &opts, handed(7), 0.0);
        assert_eq!(sol.status, Status::Optimal);
        assert!((sol.objective - 1.0).abs() < 1e-9, "{}", sol.objective);
        assert!(sol.phase1_dual_handoff);
        assert!(sol.iters >= 7, "the primal's pivots count ({})", sol.iters);
    }

    /// A spent iteration cap or time limit ends the solve where the primal stopped: the hand-off
    /// never runs past the caller's limits.
    #[test]
    fn a_spent_limit_keeps_the_primal_result() {
        let lp = small();
        let capped = Options {
            driver: Driver::Primal,
            max_iters: 7,
            ..Options::default()
        };
        let sol = dual_after_primal_phase1(&lp, &capped, handed(7), 0.0);
        assert_eq!(sol.status, Status::IterationLimit);
        assert_eq!(sol.iters, 7);
        let timed = Options {
            driver: Driver::Primal,
            time_limit: Some(1.0),
            ..Options::default()
        };
        let sol = dual_after_primal_phase1(&lp, &timed, handed(7), 1.5);
        assert_eq!(sol.status, Status::IterationLimit);
        assert_eq!(sol.iters, 7);
    }
}
