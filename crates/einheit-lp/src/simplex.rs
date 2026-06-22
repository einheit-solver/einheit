//! The simplex driver: solve an [`Lp`] to a proven optimum / infeasible / unbounded.
//!
//! Milestone 1–2 (issue #4) is a **bounded-variable primal simplex** on the augmented system
//! `[A | -I]` (one logical/slack per row, the slack basis as the trivial start), two-phase
//! (phase 1 drives out bound infeasibility), with a baseline **Dantzig** pricing rule and a
//! standard ratio test plus a Bland anti-cycling fallback. Correctness first — sparse LU, the
//! dual driver, Devex pricing, and warm-start are later milestones and stay behind interfaces
//! (ADR 0002).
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
//! the duals. These go through the pluggable [`Basis`] seam (ADR 0002): the
//! driver is generic over the factorization, so it is statically dispatched on the hot path. The
//! milestone 3 default is a **sparse LU** with Markowitz threshold pivoting and a product-form eta
//! update ([`SparseLu`]); the milestone 1–2 dense `B⁻¹`
//! ([`DenseInverse`](crate::basis::DenseInverse)) remains behind the same seam as a reference.
//!
//! Implemented by `math-engineer`. See `wiki/architecture/einheit-lp/simplex-driver.md`,
//! `basis-factorization.md`, `pricing.md`, `ratio-test.md`, and `lp-numerics.md`.

use crate::basis::{Basis, BasisColumns, SparseLu, SparseVec};
use crate::model::{Lp, Sense};
use crate::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use crate::pricing::{self, Devex, PivotInfo, PriceView, Pricing};
use crate::ratio_test::{self, LeaveAt, RatioTest, RatioView, Standard};
use crate::scaling::Scaler;
use crate::solution::{PhaseBreakdown, PhaseStats, Solution, Status};

/// FTRAN-residual tolerance that triggers an early refactorize (lp-numerics: "refactorize when
/// `‖Bx − a‖` grows past a tolerance"). When the entering column's recovered residual
/// `‖B·(B⁻¹a_q) − a_q‖∞` exceeds this, the product-form eta chain has drifted enough to risk
/// misleading the ratio-test (a long chain can otherwise drift into a *false* unbounded
/// declaration on ill-conditioned bases), so we rebuild the factorization. This is the
/// conditioning-adaptive replacement for a fixed eta-count cap: well-conditioned instances run a
/// long, cheap chain; ill-conditioned ones refactorize early. `1e-7` matches the feasibility scale.
const REFACTOR_RESIDUAL_TOL: f64 = 1e-7;

/// How often (in pivots) to measure the FTRAN residual. **Every pivot** — on ill-conditioned bases
/// (greenbea) the eta chain can drift past tolerance within a handful of pivots, and a stale `col`
/// then misfires the ratio test into a *wrong* status (false infeasible/unbounded). Correctness is
/// existential, so we check every iteration; the residual is a sparse `B·col` product (cost on the
/// order of one FTRAN), and skipped entirely while the eta chain is too short to have drifted (see
/// [`Solver::refactorize_if_drifted`]). Itself a future hyper-sparse target.
const RESIDUAL_CHECK_EVERY: u64 = 1;

/// Don't bother measuring the residual until the eta chain is at least this long — a freshly
/// refactorized basis (few etas) has negligible drift, so the check is pure overhead there. This
/// keeps the common case (short chains right after a refactorize) free.
const RESIDUAL_CHECK_MIN_ETAS: usize = 4;

/// **Dual steepest-edge** weight floor (`kMinDualSteepestEdgeWeight`): the rank-1 update can drive a
/// reference weight `wᵢ` arbitrarily small, and dividing the infeasibility by a near-zero norm would
/// over-prefer a numerically fragile leaving row. Clamp every updated weight to this tiny positive
/// floor — HiGHS's `kMinDualSteepestEdgeWeight`. (`dual-driver-design`, the DSE recurrence.)
const DSE_MIN_WEIGHT: f64 = 1e-4;

/// **Dual steepest-edge** weight-acceptance ratio for the CHUZR **write-back-on-select** drift control
/// (HiGHS `kAcceptDseWeightThreshold`). When a candidate leaving row `p` is chosen, its cheap weight is
/// validated against the **exact** `‖B⁻ᵀeₚ‖² = ρᵀρ` formed from the selection BTRAN (already computed —
/// free): accept iff `cheap ≥ DSE_ACCEPT_RATIO · exact`; otherwise the cheap weight had rotted
/// *too small* (so the row looked over-attractive), so write back the exact weight and **re-choose**.
/// This is HiGHS's *entire* DSE drift control — there is **no** weight recompute anywhere (the
/// `assessDSEWeightError` stat is diagnostic-only, never read in the solve path; the two reinvert
/// triggers are non-DSE). Rotted non-pivotal weights self-correct because a collapsed weight wins
/// selection, gets validated, and is overwritten. (`dual-driver-design`, the DSE drift-control.)
const DSE_ACCEPT_RATIO: f64 = 0.25;

/// **#22 DSE weight-rot guard — divergence trigger** (HiGHS `kMaxAllowedDualSteepestEdgeWeightRatio`,
/// the steepest-edge analogue of Devex's `kMaxAllowedDevexWeightRatio = 3`). HiGHS triggers an exact
/// whole-vector weight recompute when the *worst* per-CHUZR ratio between the cheap (updated) weight and
/// its exact `ρᵀρ` exceeds this. Our reference weights are **norms-squared**, so the linear ratio bound
/// `3` is squared here: `max(updated/exact, exact/updated) > 9`. The accept-threshold
/// ([`DSE_ACCEPT_RATIO`]) already forms both quantities per candidate, so this is **free** to observe —
/// it catches the *broad* rot (many rows drifted at once) the lazy per-row write-back cannot, which is
/// what storms `greenbea`/`25fv47` (#339/#376). (`dse-weight-refresh`, the #25 trace.)
const DSE_DIVERGENCE_RATIO_MAX: f64 = 9.0;

/// **#22 DSE weight-rot guard — periodic-reset floor** (a *rare* safety net, **not** the primary cadence).
/// The divergence trigger ([`DSE_DIVERGENCE_RATIO_MAX`]) is the responsive layer; this periodic floor is
/// only the backstop against slow, broad rot that never spikes any single candidate past the ratio.
///
/// **Why this is far larger than HiGHS's `kMinAbsNumberDevexIterations = 25` (#396).** HiGHS's layer-2
/// periodic reset rebuilds the *Devex reference framework* — a cheap reset-reference-weights-to-`1` memset.
/// Our recompute is an **exact** `‖B⁻ᵀeᵢ‖²` pass: `m` BTRANs ([`recompute_dse_weights`](Self::recompute_dse_weights)),
/// orders of magnitude more expensive. Firing *that* every 25 pivots is what made smart-#22 wall-NEGATIVE
/// (`greenbea` `376` recomputes ≈ `900k` BTRANs, `4.16→20.98s` — see [[dse-weight-rot-guard-22-design]]).
/// HiGHS keeps its *exact* m-BTRAN recompute on the **refactorize cadence** (its layer 3) — and so do we:
/// [`refactorize_basis`](Self::refactorize_basis) recomputes the weights on every from-scratch rebuild
/// (~every `DEFAULT_ETA_BUDGET` pivots). So the periodic floor here is set well **above** that rebuild
/// cadence; in a normal solve a refactorize-tied recompute resets the clock before this floor is reached,
/// and the floor only fires if the basis runs an unusually long stretch between refactorizes. The actual
/// period is `max(this, m / RLV_DIVISOR)`. (`dse-weight-refresh`, the #25 trace; #396 cost correction.)
const DSE_RECOMPUTE_PERIOD_MIN: u64 = 250;

/// **#22 DSE weight-rot guard — relative-period divisor.** The periodic-reset cadence is
/// `max(DSE_RECOMPUTE_PERIOD_MIN, m / DSE_RECOMPUTE_PERIOD_DIVISOR)`. Set so the relative term only
/// overrides the floor on very large bases (`m > 250 · DIVISOR`), keeping the periodic recompute a rare
/// backstop above the refactorize cadence rather than a per-`m/100`-pivot exact m-BTRAN storm (#396).
/// (`dse-weight-refresh`, the #25 trace.)
const DSE_RECOMPUTE_PERIOD_DIVISOR: u64 = 25;

/// Safety cap on CHUZR write-back **re-choices** per dual iteration, as a multiple of `m`. Each
/// write-back strictly *raises* the rejected row's weight to its exact `ρᵀρ` (reject ⇒ cheap `<`
/// exact), so a given row is rejected at most once before its weight is exact — the loop provably
/// terminates in `≤ m` re-choices. The cap must therefore be `≥ m`, or it truncates the correction and
/// accepts a still-rotted row (measured: a cap of `10` made `25fv47` 61 570 iters vs `4 625` uncapped —
/// our solves drift far more than HiGHS's, so MANY rows can be rotted at once and the write-back must
/// run to completion). Set to `2·m` as a pure paranoia backstop against a round-off corner; it should
/// never bind. (`dual-driver-design`, the DSE drift-control.)
const DSE_MAX_RECHOOSE_PER_M: u32 = 2;

/// How far from the end of the eta budget to start the per-pivot x_B resync (#186).
/// The x_B resync threshold is computed per-solve as `budget.saturating_sub(XB_RESYNC_MARGIN)`
/// (i.e. the last `XB_RESYNC_MARGIN` pivots before any forced rebuild), so the guard is budget-
/// relative rather than a fixed constant:
///
/// | budget | threshold | resyncs/window |
/// |--------|-----------|---------------|
/// | 200 (default) | 150 | ~50 |
/// | 150 (issue #186 case) | 100 | ~50 |
/// | 50 (tight, diagnostic) | 4 (clamped to `RESIDUAL_CHECK_MIN_ETAS`) | ~46 |
///
/// The incremental `x_B` update (`x_B ← x_B − t·dir·col`) accumulates round-off as the chain
/// grows; near the end of the chain — e.g. an eta-budget-capped solve of an ill-conditioned LP
/// (`greenbea` at budget 150 under the #49 cap8 Markowitz order) — that drift corrupts the
/// ratio test into wrong leaving/step choices and a *false* `Infeasible`/`Unbounded` (the
/// entering-column FTRAN residual is already tiny, so this `x_B` drift is the actual culprit
/// — issue #186). A budget-relative threshold fires only near the budget boundary where drift is
/// worst, rather than firing midway through the chain and paying O(m) per pivot unnecessarily.
const XB_RESYNC_MARGIN: usize = 50;

/// **#223 cost-perturbation** constants (HiGHS `initialiseCost` / the `near_optimal` gate). The
/// perturbation is applied only when the basis is *not* near-optimal: fewer than
/// [`PERTURB_NEAR_OPTIMAL_COUNT`] primal infeasibilities **and** the worst below
/// [`PERTURB_NEAR_OPTIMAL_MAX`] (HEkkDual.cpp). Magnitude `base = PERTURB_MULTIPLIER · PERTURB_SCALE ·
/// max|c|`; per-column `xpert = (1 + rand)·(|c|+1)·base`, signed toward the variable's dual-feasible
/// bound. The RNG is seeded by [`PERTURB_SEED`] for reproducibility (ADR 0003).
const PERTURB_NEAR_OPTIMAL_COUNT: usize = 1000;
const PERTURB_NEAR_OPTIMAL_MAX: f64 = 1e-3;
const PERTURB_MULTIPLIER: f64 = 1.0;
const PERTURB_SCALE: f64 = 5e-7;
const PERTURB_SEED: u64 = 0x2545_F491_4F6C_DD1D;

/// **#513 positive-edge — fixed RNG seed** for the random aggregate `wDual = Σ_{j∈D} ρ_j·A_j`
/// (reproducibility, ADR 0003 — no wall-clock-dependent randomness). Each dual-degenerate nonbasic
/// column `j ∈ D` gets a deterministic pseudo-random weight `ρ_j = scaled(splitmix(PE_SEED ⊕ j))` in
/// `[−5e6, 5e6]` (CLP's `randomNumberGenerator` range), summed into the row-space aggregate before the
/// single FTRAN. Distinct from [`PERTURB_SEED`] so the two RNG streams never alias.
const POSITIVE_EDGE_SEED: u64 = 0xA0F2_3C19_57BD_8E41;

/// **#513 positive-edge — `ρ_j` magnitude** (CLP seeds `ρ ∈ [−5e6, 5e6]`). The aggregate is a *random*
/// combination so any true component in the degenerate subspace survives with probability 1; the exact
/// scale does not change the classification (it would have to cancel against
/// [`POSITIVE_EDGE_EPS_COMPAT`] to round-off), but matching CLP keeps the tolerance reasoning portable.
const POSITIVE_EDGE_RHO_SCALE: f64 = 5e6;

/// **#513 positive-edge — `epsDegeneracy`** (CLP `1e-4`): a nonbasic variable counts as **dual-degenerate**
/// (in the set `D`) when `|d̄_j| ≤` this. These are where the zero-length dual steps live.
const POSITIVE_EDGE_EPS_DEGEN: f64 = 1e-4;

/// **#513 positive-edge — `epsCompatibility`** (CLP `1e-7·100 = 1e-5`): basic row `i` is **compatible**
/// (its pivot is non-degenerate) when `|wDual[i]| <` this after the FTRAN. Too loose mislabels rows
/// compatible (re-introducing degenerate pivots); too tight finds none.
const POSITIVE_EDGE_EPS_COMPAT: f64 = 1e-5;

/// **#513 positive-edge — refresh cadence** (CLP `iInterval_ = 100`): the compatibility partition (and
/// the aggregate FTRAN behind it) is rebuilt at most once every this many pivots, so the one FTRAN
/// amortizes over ~100 iterations instead of per pivot. A from-scratch refactorize forces an early
/// rebuild (jump-detection — the partition is stale once `B⁻¹` changed wholesale).
const POSITIVE_EDGE_CADENCE: u64 = 100;

/// **#513 positive-edge — default band/preference factor `psi`** used when [`Options::dual_positive_edge`]
/// is armed but [`Options::dual_positive_edge_psi`] is `None` (CLP uses ~`0.5`). A compatible row is
/// preferred whenever its merit clears `psi · best_incompatible` — so smaller `psi` is more aggressive.
/// At `psi ≥ 1` the preference is off (pure DSE); the armed default is deliberately `< 1` so that
/// `dual_positive_edge: true` alone actually steers (the bit-identical-to-off config is `psi ≥ 1`).
const POSITIVE_EDGE_DEFAULT_PSI: f64 = 0.5;

/// Which simplex driver runs the solve (ADR 0002 pluggable strategy, selected on [`Options`]).
///
/// The driver is the *loop* — primal drives out dual (reduced-cost) infeasibility from a
/// primal-feasible basis; dual drives out primal (bound) infeasibility from a dual-feasible basis
/// (`dual-simplex`). Both share the same [`Basis`] factorization, hyper-sparse FTRAN/BTRAN, and pivot
/// machinery; only the per-iteration choice of leaving/entering variable differs (see
/// `dual-driver-design`).
///
/// [`Primal`](Driver::Primal) is the **default** — the dual stays opt-in until it is proven on the hard
/// tier (the #131 milestone). This selector is the load-bearing API the correctness gate and the
/// benchmark harness wire to (`Options { driver: Driver::Dual, .. }` composes with every `solve_with*`
/// entry point for free, no new overloads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Driver {
    /// The bounded-variable **primal** simplex (the milestone 1–3 driver). The compiled default.
    #[default]
    Primal,
    /// The **dual** simplex (#131): keep the basis dual-feasible, drive out primal infeasibility. The
    /// factor-2 iteration-count lever on the SGM-dominating instances (`iteration-count-levers`).
    Dual,
}

/// Which **dual** leaving-variable (pricing) rule the [`Driver::Dual`] loop uses (ADR 0002 pluggable
/// strategy, selected on [`Options`]). This is the *dual-side* analogue of the primal
/// [`Pricing`] trait — but DSE is **row-indexed** (a weight per basic
/// variable / per leaving row, `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`), not column-indexed like primal Devex, so it lives on
/// its own seam here rather than through `Pricing` (see `dual-driver-design`, the DSE section). It has
/// **no effect on the primal driver** — the primal never reads it.
///
/// [`DualDantzig`](EdgeWeightMode::DualDantzig) is the **default**: the [`Driver::Dual`] phase-2 spine
/// (#137) behaves identically to before this knob existed. [`DualSteepestEdge`](EdgeWeightMode::DualSteepestEdge)
/// is the #139 lever — choose the leaving row by infeasibility ÷ edge norm — opt-in until proven on the
/// hard tier (greenbea the headline, the ~1.47× pricing half of the iteration gap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EdgeWeightMode {
    /// **Dantzig** leaving rule: pick the most primal-infeasible basic variable (raw `|Δ|`). Cheap per
    /// step, the #137 spine's behavior and the DSE oracle. No per-pivot weight state.
    #[default]
    DualDantzig,
    /// **Dual steepest-edge** (#139): pick the leaving row by `Δ² / wᵢ`, where `wᵢ ≈ ‖B⁻ᵀeᵢ‖²` is the
    /// reference edge weight, updated each pivot (Forrest–Goldfarb) and kept honest against an exact
    /// recompute. Fewer dual pivots; one extra FTRAN (`τ = B⁻¹ρ`) per iteration is its whole marginal
    /// cost over Dantzig (`dual-driver-design`).
    DualSteepestEdge,
}

/// How the [`Driver::Dual`] reaches **dual feasibility** from a cold all-logical root (its phase 1).
/// Both land a dual-feasible basis at the **true** costs before the phase-2 spine; they differ in
/// *how*, and that difference is the whole [[2026-06-12-dual-handoff-cleanup-rootcause|#267]] story.
///
/// [`CostShift`](DualPhase1::CostShift) is the #141 spine: shift the wrong-signed nonbasic costs to
/// zero their reduced cost, reach the *shifted* optimum, then unshift and run a primal cleanup. The
/// unshift cascades when a shifted column went basic (greenbea: 2 shifts → 1147 dual violations → an
/// 8130-pivot primal cleanup, ~44% of the dual wall). [`BoundFlip`](DualPhase1::BoundFlip) is the
/// #267 structural fix: run the dual simplex itself on a **synthetic-bound subproblem** at the true
/// costs so it reaches dual feasibility with its own feasibility-maintaining pivots — no shift to
/// unwind, no handoff, the cleanup gone structurally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DualPhase1 {
    /// **Cost-shifting** phase 1 (#141): shift wrong-signed nonbasic reduced costs to zero, then a
    /// post-phase-2 unshift + primal cleanup re-optimizes under the true costs. The compiled default
    /// until [`BoundFlip`](DualPhase1::BoundFlip) is proven a net win on the broad-9.
    #[default]
    CostShift,
    /// **Bound-flipping** phase 1 (#267): replace the primal bounds with a synthetic box per the sign
    /// of each nonbasic cost so the all-logical basis is dual-feasible *for the synthetic problem* at
    /// the true costs, run the phase-2 spine to drive the synthetic primal infeasibility (= the sum of
    /// dual infeasibilities) to zero, then restore the true bounds. No cost shift, no handoff cleanup.
    BoundFlip,
}

/// Row threshold for [`PresolveMode::Auto`]: presolve runs when the model has at least this
/// many rows. Calibrated against the broad-9 (#321): the confirmed non-regressing instances are
/// `greenbea` (2 392 rows, 1.53× win) and `80bau3b` (2 262 rows, 0.97× neutral) — both above
/// this line. All medium-tier losses (degen3 1 503, ganges 1 309, sctap2 1 090, ship08l 778) and
/// the remaining hard instance (25fv47 821) fall below it. `25fv47` is a 1.37× win at this build
/// but excluded conservatively — the threshold can be lowered later once degen3/ganges regressions
/// close via stronger reductions (#224). Revisit when the reduction set changes materially.
pub const PRESOLVE_AUTO_ROWS_THRESHOLD: usize = 2_000;

/// Whether and how to run [`DefaultPresolve`] before a solve.
///
/// Selected on [`Options::presolve`]; the default is [`Auto`](PresolveMode::Auto).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PresolveMode {
    /// Never presolve. The escape hatch for benchmarking / correctness gating on the raw model
    /// and the historical #17/#260 default (now superseded by [`Auto`](PresolveMode::Auto)).
    Off,
    /// Always presolve, unconditionally. Use for A/B benchmarking or when you know the model is
    /// large and highly reducible.
    On,
    /// **Default.** Presolve only when the model's row count ≥ [`PRESOLVE_AUTO_ROWS_THRESHOLD`]
    /// (#321). Post-#304 measurements show presolve is a genuine win on the large hard-tier
    /// instances (greenbea 1.53×, 80bau3b 0.97×) but net-negative on the medium tier (0.89×)
    /// because pass-cost overhead exceeds the reduction saving on smaller models; the row gate
    /// captures the former without paying overhead on the latter.
    #[default]
    Auto,
}

/// Tunables for a solve. Numeric defaults follow the no-invented-numbers rule
/// (`wiki/requirements/correctness.md`) and are documented where chosen.
#[derive(Debug, Clone)]
pub struct Options {
    /// Primal feasibility tolerance `ε_feas`.
    pub feasibility_tol: f64,
    /// Optimality (reduced-cost) tolerance.
    pub optimality_tol: f64,
    /// Hard cap on simplex iterations before returning [`crate::Status::IterationLimit`].
    pub max_iters: u64,
    /// Wall-clock cap on a solve, in seconds; `None` (the default) means no time limit. Checked at
    /// the top of every simplex loop alongside [`max_iters`](Options::max_iters); exceeding it exits
    /// with [`crate::Status::IterationLimit`] — the same "resource cap hit, no answer" contract as
    /// the iteration cap, never a false Optimal/Infeasible. The benchmark guard rail (#342): a
    /// non-converging solve fails fast instead of grinding toward the 1M-iteration cap.
    pub time_limit: Option<f64>,
    /// Which simplex driver runs the solve (primal / dual). Defaults to [`Driver::Primal`]; the dual
    /// is opt-in behind this selector (ADR 0002) until proven on the hard tier (#131).
    pub driver: Driver,
    /// Which dual leaving-row (edge-weight) rule the [`Driver::Dual`] loop uses. Defaults to
    /// [`EdgeWeightMode::DualDantzig`] (the #137 spine behavior); [`EdgeWeightMode::DualSteepestEdge`]
    /// is the #139 lever. **Ignored by the primal driver** (ADR 0002, behind the dual's own seam).
    pub edge_weight: EdgeWeightMode,
    /// How the [`Driver::Dual`] reaches dual feasibility from a cold root (its phase 1). Defaults to
    /// [`DualPhase1::CostShift`] (the #141 spine); [`DualPhase1::BoundFlip`] is the #267 structural
    /// fix that eliminates the post-handoff primal cleanup. **Ignored by the primal driver** and by a
    /// warm-started dual root (already dual-feasible — no phase 1 runs). Behind this seam (ADR 0002)
    /// until proven a net win on the broad-9.
    pub dual_phase1: DualPhase1,
    /// **#223 anti-degeneracy dual cost perturbation.** When `true`, the [`Driver::Dual`] perturbs the
    /// costs (directed toward each variable's dual-feasible bound) before phase 2 — but **only when the
    /// basis is not already near-optimal** — to break ties/degeneracy that stall the dual on
    /// ill-conditioned instances (HiGHS `initialiseCost`). The perturbation is removed at the cleanup /
    /// declaration boundary (strip → recompute → re-enter the dual), so the returned optimum is at the
    /// **true** costs. **Default `false`** (opt-in, ADR 0002): a removal-cost lever paid only when
    /// degeneracy is a real risk; ignored by the primal driver and by a warm-started dual root. Uses a
    /// fixed RNG seed for reproducibility (ADR 0003).
    pub dual_perturb: bool,
    /// Iteration count after which the **dual** loop switches to Bland's anti-cycling rule (#185).
    /// `None` (the default) keeps the production trigger `ntot·8 + 200` — the byte-identical fast
    /// path. A correctness gate sets it low to force the lowest-index Bland path on a real instance
    /// without a fragile large-instance floating-point stream (`tests/dual_driver_gate.rs` Gate 2).
    pub dual_bland_iters: Option<u64>,
    /// **#140 bound-flipping ratio test (BFRT).** When `true`, the [`Driver::Dual`] phase-2 ratio test
    /// takes the **long step**: instead of stopping at the first (smallest) breakpoint, it extends the
    /// dual step *through* the breakpoints of **boxed** nonbasic variables, flipping each to its
    /// opposite bound, until the accumulated primal motion covers the leaving variable's full
    /// bound-to-bound delta. One CHUZR + one aggregated flip-FTRAN drives many flips plus the single
    /// real pivot — far fewer pivots on **boxed** LPs (its reach is the boxed-variable fraction:
    /// `80bau3b` ~30 %, `ganges` ~24 %, `greenbea` ~5 %; **inert** on the 0 %-boxed instances incl.
    /// `degen3`/`25fv47`). **Default `false`** (opt-in, ADR 0002): the standard smallest-ratio test
    /// stays the default until BFRT is proven a net win on the boxed broad-9 instances. Ignored by the
    /// primal driver. Shares the `flipBound` primitive with [`DualPhase1::BoundFlip`] (#267), so the two
    /// compose. Result value (not vertex) matches the standard test — a batched efficiency, not a
    /// different optimum.
    pub bound_flip_ratio: bool,
    /// **#663 column-scatter U-back-solve.** When `true`, the dense FTRAN U-back-solve runs as a
    /// column-elimination scatter (HiGHS `ftranU` shape — independent stores that pipeline) instead of
    /// the shipped row dot-product (a serial loop-carried reduction). The #657 spike measured the
    /// reshape at 2.2–3.9× the dot-product isolated (~5–10% broad-9 wall ceiling). **Default `false`**
    /// (opt-in, ADR 0002): NOT bit-identical — the column-major accumulation reassociates the U-solve
    /// sum (≤1ulp/step) and can flip a ratio-test tie (a different-but-valid vertex, same optimum;
    /// REQ-CORRECT-05 / DASA), so it stays a measure-first, oracle-gated, broad-9-ABBA lever until
    /// proven a net wall win. Affects only [`SparseLu`]; ignored by the dense-inverse oracle.
    pub u_back_colscatter: bool,
    /// **#359 largeAlpha pivot-quality band — the dual ratio test's Harris relaxation.** `None` (the
    /// default) keeps the exact smallest-ratio test: the entering variable is the global minimum-ratio
    /// breakpoint, with the largest-pivot tiebreak confined to a `feasibility_tol` band (~`1e-7`). When
    /// `Some(τ)`, the [`Driver::Dual`] ratio test instead runs HiGHS's **largeAlpha** two-pass: it
    /// admits every breakpoint whose ratio is within a **relative Harris band** `τ·(1 + t_min)` of the
    /// minimum `t_min` (a *bounded* dual-infeasibility), then enters the one with the **largest pivot
    /// `|α_pj|`** among those — but only if that pivot clears `min(0.1·maxα, 1)`, HiGHS's stable-pivot
    /// floor. On degenerate rows whose breakpoints cluster at near-zero ratio (greenbea), this lands a
    /// pivot up to ~10× larger where the exact test takes a tiny, numerically fragile one — fewer, more
    /// stable pivots. **Default `None`** (opt-in, ADR 0002): a measure-first lever (one tolerance) until
    /// proven a net iteration win on the broad-9. Ignored by the primal driver; disabled under Bland
    /// (the lowest-index anti-cycling rule must hold) and under BFRT (which has its own group-largest-α
    /// pick). HiGHS `dual_simplex_pivot_growth_tolerance` / `chooseFinalLargeAlpha`.
    pub dual_pivot_growth: Option<f64>,
    /// **#22 DSE weight-rot guard — measurement seam (provisional).** When `Some(n)`, the [`Driver::Dual`]
    /// steepest-edge loop does an **exact whole-vector recompute** of the reference edge weights
    /// (`recompute_dse_weights`) every `n` accepted pivots, discarding the
    /// round-off the Forrest–Goldfarb recurrence accumulates. **Default `None`** (off — the lazy per-row
    /// CHUZR write-back is the only drift control, as today). This forced-periodic recompute is a
    /// *measure-first probe* — does killing the rot reduce the CHUZR re-choose storm (`greenbea` 20.67/iter,
    /// `25fv47` 12.99/iter)? — to be replaced by a **divergence-triggered** recompute (the smart trigger,
    /// pending the HiGHS weight-accuracy trace). Ignored under Dantzig and the primal driver. An
    /// iteration-efficiency lever; not bit-identical (a recompute changes the pivot sequence).
    pub dual_dse_recompute_interval: Option<u64>,
    /// **#22 DSE weight-rot guard — the productized smart trigger.** When `true`, the [`Driver::Dual`]
    /// steepest-edge loop does an **exact whole-vector recompute** of the reference edge weights
    /// (`recompute_dse_weights`) on HiGHS's 3-layer schedule instead of a
    /// fixed cadence (the [`dual_dse_recompute_interval`](Self::dual_dse_recompute_interval) probe):
    /// 1. **divergence** — when the worst per-CHUZR ratio between the cheap (updated) weight and its exact
    ///    `ρᵀρ` exceeds `DSE_DIVERGENCE_RATIO_MAX` (`9`), catching the *broad* rot that storms CHUZR;
    /// 2. **periodic** — a *rare* backstop floor every `max(DSE_RECOMPUTE_PERIOD_MIN, m/DSE_RECOMPUTE_PERIOD_DIVISOR)`
    ///    pivots, set **above** the refactorize cadence so layer 3 is the de-facto periodic reset (#396);
    /// 3. **refactorize** — once at every from-scratch refactorize (the `m`-BTRAN rebuild already pays).
    ///
    /// Unlike the fixed-interval probe this fires **mostly on real rot** (the divergence trigger) plus the
    /// refactorize cadence — so a no-storm instance (`degen3`, `ganges`) pays little. The periodic floor is
    /// the cost knob: it was originally `25` pivots (a mistaken mapping of HiGHS's *cheap* Devex framework reset onto
    /// our *exact* m-BTRAN pass), which made the guard wall-negative (`greenbea` `376` recomputes,
    /// `4.16→20.98s`); #396 raises it well above the refactorize cadence so the exact recompute is rare.
    /// **Default `false`** (off — bit-identical, the lazy write-back is the only drift control as today).
    /// Ignored under Dantzig and the primal driver. `dse-weight-refresh` (the #25 HiGHS trace).
    pub dual_dse_smart_refresh: bool,
    /// **#513 dual positive-edge pricing (Omer/Towhidi/Soumis 2015) — ARMED in the carry (default-on,
    /// verified 0.855× broad-9 wall win, lead-authorized 2026-06-19).** When `true`, the
    /// dual leaving-row selection (`dual_choose_leaving`, CHUZR) overlays
    /// a **degeneracy compatibility filter** on the base (DSE) merit: among the infeasible candidate rows
    /// the base pricer scores within a band of the best, prefer one whose pivot is **non-degenerate**
    /// (positive-length step). Compatibility is the source-verified dual algorithm (COIN-OR CLP
    /// `ClpPESimplex`/`ClpPEDualRowSteepest`, Towhidi thesis):
    ///
    /// 1. dual-degenerate column set `D = {nonbasic j : |d̄_j| ≤ POSITIVE_EDGE_EPS_DEGEN}`;
    /// 2. random aggregate `wDual = Σ_{j∈D} ρ_j·A_j` (each degenerate var's **structural** column, a
    ///    slack contributing its unit column, scaled by a deterministic seeded `ρ_j ∈ [−5e6, 5e6]`);
    /// 3. **one FTRAN** `wDual ← B⁻¹·wDual` (the whole per-refresh cost — a single triangular solve of
    ///    the aggregate, *not* a solve per candidate);
    /// 4. basic row `i` is **compatible** iff `|wDual[i]| < POSITIVE_EDGE_EPS_COMPAT`.
    ///
    /// The compatibility partition is rebuilt on a **cadence**
    /// (`positive_edge_refresh`, ~every `POSITIVE_EDGE_CADENCE` iters,
    /// jump-reset on refactorize) — *not* per pivot — so the FTRAN amortizes. It does **not** replace the
    /// DSE ranking; it breaks DSE's near-ties toward a productive step (the [`Self::dual_positive_edge_psi`]
    /// gated preference), so it composes with exact DSE and #223 perturbation. Non-bit-identical (changes
    /// the pivot path among DSE near-ties) → oracle-gated. Now the compiled default (the [[carry-identity
    /// guard]] pins it armed); set `false` to recover the pre-#513 #16 carry. Ignored under the primal
    /// driver. See `positive-edge-design` + `positive-edge-pricing`.
    pub dual_positive_edge: bool,
    /// **#513 positive-edge band/preference factor `psi ∈ (0,1]`** (CLP's "bidimensional factor"). The
    /// CHUZR scan tracks the best **incompatible** merit and the best **compatible** merit; a compatible
    /// row is preferred whenever its merit clears `psi · best_incompatible` — so `psi` is a *gated
    /// preference*, not a tie-break: smaller `psi` is more aggressive (accept a compatible row whose DSE
    /// merit is up to `1/psi×` worse than the incompatible best), and `psi ≥ 1` disables the preference
    /// (pure DSE — the bit-identical-to-off config the oracle gate's control arm relies on).
    ///
    /// `None` (the default) uses the armed default `POSITIVE_EDGE_DEFAULT_PSI` (`0.5`, CLP's value),
    /// so `dual_positive_edge: true` alone steers. Set `Some(1.0)` to arm the machinery but never
    /// override (observe-only). Ignored unless [`Self::dual_positive_edge`] is `true` and the dual+DSE driver
    /// is active.
    pub dual_positive_edge_psi: Option<f64>,
    /// Whether and when to run [`DefaultPresolve`] before the solve (#27, #321).
    ///
    /// - [`PresolveMode::Off`] — never presolve (the historical #17/#260 default, now the explicit
    ///   escape hatch for benchmarking / correctness gating on the raw model).
    /// - [`PresolveMode::On`] — always presolve, unconditionally (opt-in lever; use for A/B
    ///   benchmarking or when you know the model is large enough to benefit).
    /// - [`PresolveMode::Auto`] — **the compiled default** (#321): presolve only when the model's
    ///   row count ≥ [`PRESOLVE_AUTO_ROWS_THRESHOLD`] (2 000). This is the tier-gated heuristic:
    ///   post-#304 measurements show presolve is a genuine win on large instances (greenbea 1.53×,
    ///   80bau3b 0.97×, both ≥ 2 000 rows) but net-negative on the medium tier (0.89×); the row
    ///   gate admits only the confirmed non-regressing instances, with no false fires on the medium
    ///   losers (degen3 1 503, ganges 1 309, ship08l 778 rows). Override with `Off` or `On`.
    ///
    /// Only the default [`solve`] entry honors this; the `solve_with*` strategy entries stay raw.
    pub presolve: PresolveMode,
    /// Whether to apply iterated geometric-mean matrix [scaling](crate::scaling) before the first
    /// factorization (#103/#672). **Default `false`** — the historical default solved unscaled even
    /// though the whole open-source field scales (HiGHS equilibration, Clp geometric, GLOP). Scaling
    /// shrinks the coefficient-magnitude spread (8/9 broad-9 instances escape the no-scale band, the
    /// hard tier widest at ~10⁶), which cuts both the iteration count (balanced reduced costs) and the
    /// conditioning (fewer residual refactorizes, a steadier ratio test). It is **not bit-identical**:
    /// the power-of-two factors add zero round-off, but the rebalanced reduced costs change the pivot
    /// path (a same-optimum path change, REQ-CORRECT-05 — never a wrong answer; the solution is
    /// unscaled on return so the reported `x`/objective are in original units). Gated off until the
    /// broad-9 ABBA earns it. The CLI exposes `--scale`/`--no-scale`. Composes with presolve: the
    /// reduced model is scaled, so both run.
    pub scale: bool,
}

impl Default for Options {
    fn default() -> Self {
        // Defaults match the reference solvers' simplex tolerances (HiGHS/SCIP use 1e-7).
        //
        // **The carry is the dual + DSE + cheaper-#22 arm (#16, USER-APPROVED 2026-06-19).** The
        // verified [[2026-06-14-cheaper-dse-22-396]] broad-9 win (within-run B/A 0.918× wall, all-9
        // Optimal) promoted the dual steepest-edge driver with bound-flip phase-1 and the cheaper-#22
        // smart weight-rot guard from an opt-in arm to the compiled default, replacing the primal
        // driver (9.01× HiGHS) → ~6.6× HiGHS. greenbea regresses under DSE (1.42×, the
        // [[2026-06-10-dse-greenbea-ceiling|weight-accuracy ceiling]]) but the degen3/25fv47 wins
        // (0.58× each) carry the broad-9 — eating greenbea is the deliberate trade. Each field below
        // is the arm that ABBA-measured the win; flipping any back to the primal/Dantzig value reverts
        // toward the old carry. The choice stays pluggable (ADR 0002) — `solve_with*` callers and the
        // CLI can select any other arm.
        //
        // **#513 dual positive-edge is now ARMED in the carry (LEAD-AUTHORIZED 2026-06-19).** The
        // verified [[2026-06-19-positive-edge-513-broad9-abba]] broad-9 wall win (within-run B/A 0.855×,
        // PE 14.5% faster, all-9 Optimal at the carry optimum, non-vacuous) promotes the degeneracy
        // compatibility filter from opt-in to the default. It recovers exactly the greenbea regression
        // the #16 carry ate: greenbea 0.619× wall (iters 7403→5639, −24%) and degen3 0.700× cash to
        // wall, outweighing the priced-out 25fv47 1.100× / 80bau3b 1.038× the compatibility preference
        // costs on the less-degenerate tier. `dual_positive_edge_psi: Some(0.5)` is the verified band
        // the win was measured at; a future psi sweep (#11, deferred) may pin a less-aggressive band that
        // claws back the hard-tier regressions. Reverting `dual_positive_edge` to `false` reverts to the
        // #16 carry (the [[carry-identity guard]] catches a silent revert).
        //
        // **#140/#582 BFRT (bound-flip long-step ratio test) is now ARMED in the carry.** A verified
        // ~5.9% broad-9 wall win (within-run B/A SGM 0.9415, all-9 Optimal) on top of the PE+dense-LU
        // carry; greenbea the sole regressor (1.22×) but rock-steady. Shipped UNGATED — the
        // boxed-fraction auto-gate was falsified by measurement (BFRT wins biggest on 0%-boxed
        // czprob/degen3/25fv47). See the `bound_flip_ratio` field below; the carry guard pins it on.
        Self {
            feasibility_tol: 1e-7,
            optimality_tol: 1e-7,
            max_iters: 1_000_000,
            time_limit: None,
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual_phase1: DualPhase1::BoundFlip,
            dual_perturb: false,
            dual_bland_iters: None,
            // #140/#582 BFRT (long-step bound-flipping dual ratio test) is part of the carry since the
            // #582 promotion: a verified ~5.9% broad-9 wall win (within-run B/A SGM 0.9415, all-9
            // Optimal) on top of the PE+dense-LU-fuse carry. greenbea is the sole regressor (1.22×) but
            // rock-steady; it cannot turn BFRT off where it wins biggest (the falsified boxed-fraction
            // auto-gate). The [[carry-identity guard]] catches a silent revert to `false`.
            bound_flip_ratio: true,
            // #663: opt-in (default off) — NOT bit-identical, measure-first oracle-gated lever.
            u_back_colscatter: false,
            dual_pivot_growth: None,
            dual_dse_recompute_interval: None,
            dual_dse_smart_refresh: true,
            dual_positive_edge: true,
            // Explicit Some(0.5) (not None→const): the verified band the 0.855× broad-9 win was
            // measured at (#561), and the exact value the carry-identity guard (#558) asserts. A psi
            // sweep (#11, deferred) may pin a less-aggressive band as a follow-up optimization.
            dual_positive_edge_psi: Some(0.5),
            presolve: PresolveMode::Auto,
            // #103/#672: matrix scaling is OFF by default — it changes the pivot path (not
            // bit-identical), so it ships gated behind `--scale` until the broad-9 ABBA earns it,
            // even though the field scales by default. Flip to `true` only on a verified wall win.
            scale: false,
        }
    }
}

/// Solve `lp` and return its [`Solution`].
///
/// Uses the default [`SparseLu`] basis factorization, [`Devex`] pricing, and the [`Standard`] ratio
/// test. The driver is generic over the [`Basis`], [`Pricing`], and [`RatioTest`] strategies
/// (ADR 0002); the `solve_with*` entry points select others.
///
/// **No matrix scaling is applied** — pass an explicit scaler via [`solve_with_scaler`] to enable
/// it. Scaling is off by default because it changes the pivot path (and so the benchmark) on
/// badly-scaled instances and is not unconditionally a win; see [`crate::scaling`].
#[must_use]
pub fn solve(lp: &Lp, opts: &Options) -> Solution {
    let enabled = match opts.presolve {
        PresolveMode::Off => false,
        PresolveMode::On => true,
        PresolveMode::Auto => lp.num_rows() >= PRESOLVE_AUTO_ROWS_THRESHOLD,
    };
    solve_with_presolve(lp, enabled, |model| {
        solve_with(model, opts, SparseLu::new(model.num_rows()))
    })
}

/// Wrap a `solve_fn` with explicit presolve (#27). When `enabled`, run [`DefaultPresolve`], solve the
/// reduced model, and lift the reduced primal back to the original space via the reduction log so the
/// returned [`Solution`] is always in original coordinates and its objective is re-reported on the
/// original model. When presolve *proves* infeasibility it returns [`Status::Infeasible`] with no
/// solve. When disabled, the original model is solved untouched.
///
/// `solve_fn` MUST size its own basis from the [`Lp`] it is handed (the reduced model has fewer rows
/// than the original) — e.g. `|m| solve_with(m, opts, SparseLu::new(m.num_rows()))`. This is the
/// choke point that keeps the solver presolve-agnostic; it only ever sees the model it is given.
#[must_use]
pub fn solve_with_presolve<F: Fn(&Lp) -> Solution>(
    lp: &Lp,
    enabled: bool,
    solve_fn: F,
) -> Solution {
    if !enabled {
        return solve_fn(lp);
    }
    let result = DefaultPresolve::default().presolve(lp);
    match result.status {
        // Presolve proved infeasibility structurally — no solve needed.
        PresolveStatus::Infeasible => Solution {
            status: Status::Infeasible,
            objective: f64::NAN,
            x: Vec::new(),
            iters: 0,
            residual_refactorizes: 0,
            eta_budget_refactorizes: 0,
            refactorizes: 0,
            lu_fill_peak: 0,
            lu_fill_sum: 0,
            xb_resyncs: 0,
            singular_repairs: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            positive_edge_overrides: 0,
            #[cfg(feature = "stats")]
            validation_btran_count: 0,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: 0,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: 0,
            dual_cycle_breaks: 0,
            bound_flips: 0,
            bound_flip_steps: 0,
            farkas_ray: None,
            phases: PhaseBreakdown::default(),
            // Presolve-proven infeasible — no solve ran (#196 HOOK 2).
            dse_weights: None,
            basic_vars: Vec::new(),
        },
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

/// Solve `lp` with an explicit [`Basis`] factorization (default [`Devex`] pricing and [`Standard`]
/// ratio test, **no scaling**). The factorization is rebuilt from the starting basis before the
/// first solve, so it may be passed in fresh. Used to cross-check basis implementations against the
/// same pricing.
#[must_use]
pub fn solve_with<B: Basis>(lp: &Lp, opts: &Options, basis: B) -> Solution {
    Solver::new(lp, opts, basis, Devex::new(), Standard).run()
}

/// Solve `lp` with an explicit matrix [`Scaler`] (ADR 0002), default [`SparseLu`] /[`Devex`] /
/// [`Standard`]. The scaler is applied once before the first factorization and the primal solution
/// is **unscaled** on return (the objective is already in original units — see [`crate::scaling`]).
/// This is the opt-in path; the default [`solve`] does not scale.
///
/// Pass [`GeometricMean`](crate::scaling::GeometricMean) for iterated geometric-mean scaling, the
/// fix for severely ill-conditioned instances where a relative feasibility tolerance alone is not
/// enough to certify a feasible point.
#[must_use]
pub fn solve_with_scaler<S: Scaler>(lp: &Lp, opts: &Options, scaler: &S) -> Solution {
    let basis_rows = lp.num_rows();
    solve_scaled(lp, scaler, |scaled| {
        Solver::new(
            scaled,
            opts,
            SparseLu::new(basis_rows),
            Devex::new(),
            Standard,
        )
        .run()
    })
}

/// Apply a [`Scaler`] to `lp`, solve the scaled problem with `solve_fn`, and **unscale** the primal
/// solution before returning it (the objective is already in original units — see
/// [`crate::scaling`]). When the scaler declines (an identity scaling — an already-balanced matrix,
/// or the improvement gate rejecting), the original `lp` is solved with no clone and no unscale, so
/// the well-scaled common case pays nothing.
///
/// This is the single choke point where scaling enters the solve, keeping the solver itself
/// scaling-agnostic (it only ever sees a better-conditioned `Lp`). Public so a caller composing its
/// own basis/pricer/presolve (e.g. the CLI's `--scale` path, #672) can scale the model it hands the
/// inner solve without going through [`solve_with_scaler`]'s fixed `SparseLu`/`Devex` choice.
#[must_use]
pub fn solve_scaled<S: Scaler, F: FnOnce(&Lp) -> Solution>(
    lp: &Lp,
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
    sol
}

/// Solve `lp` with an explicit [`Basis`] factorization **and** [`Pricing`] rule (default
/// [`Standard`] ratio test, **no scaling**). Both may be passed in fresh.
#[must_use]
pub fn solve_with_pricing<B: Basis, P: Pricing>(
    lp: &Lp,
    opts: &Options,
    basis: B,
    pricing: P,
) -> Solution {
    Solver::new(lp, opts, basis, pricing, Standard).run()
}

/// Solve `lp` with an explicit [`Basis`], [`Pricing`], **and** [`RatioTest`] rule — full control
/// over all three pluggable strategies (ADR 0002), **no scaling**. All may be passed in fresh. Used
/// to cross-check ratio-test rules against the same pricing and factorization.
#[must_use]
pub fn solve_with_ratio_test<B: Basis, P: Pricing, R: RatioTest>(
    lp: &Lp,
    opts: &Options,
    basis: B,
    pricing: P,
    ratio: R,
) -> Solution {
    Solver::new(lp, opts, basis, pricing, ratio).run()
}

/// **#343 visited-basis taboo — per-column hash.** Mixes a basic column index into a 64-bit value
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

/// Validate a **Farkas / dual-infeasibility ray** `y` against `lp` (#141): does it actually *prove*
/// the primal is infeasible? Returns `true` iff `y` certifies infeasibility of `{A x = s,
/// l ≤ x ≤ u, rl ≤ s ≤ ru}` ([[lp-duality]]). This is the observable oracle the validation gate's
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
/// A relatively-tiny `z_j` (noise from the BTRAN through an ill-conditioned basis) is zeroed against
/// the feasibility scale before it can spoil an interval bound, mirroring HiGHS's `small_matrix_value`
/// guard in `proofOfPrimalInfeasibility`.
#[must_use]
pub fn farkas_ray_is_valid(lp: &Lp, y: &[f64], feas_tol: f64) -> bool {
    let n = lp.num_cols();
    let m = lp.num_rows();
    if y.len() != m {
        return false;
    }
    // z_j = (Aᵀ y)_j over the sparse columns of A.
    let mut z = vec![0.0; n];
    for (j, zj) in z.iter_mut().enumerate() {
        let mut s = 0.0;
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            s += lp.val[k] * y[lp.row_idx[k]];
        }
        *zj = s;
    }

    // The reachable interval of `z·x` over the column boxes, and of `yᵀs` over the row boxes. A
    // coefficient pointing toward an infinite bound makes that side unbounded (`±∞`), which can never
    // be disjoint from the other — so a finite-gap certificate needs the relevant bounds finite.
    let interval = |coeffs: &[f64], lo: &[f64], hi: &[f64]| -> (f64, f64) {
        let mut min = 0.0;
        let mut max = 0.0;
        for (i, &c) in coeffs.iter().enumerate() {
            // Drop noise-level coefficients (relative to the feasibility scale) before they bound an
            // interval — the same guard HiGHS applies to the ray projection.
            if c.abs() <= feas_tol {
                continue;
            }
            if c > 0.0 {
                min += c * lo[i];
                max += c * hi[i];
            } else {
                min += c * hi[i];
                max += c * lo[i];
            }
        }
        (min, max)
    };

    let (zx_min, zx_max) = interval(&z, &lp.col_lower, &lp.col_upper);
    let (ys_min, ys_max) = interval(y, &lp.row_lower, &lp.row_upper);

    // Disjoint reachable intervals ⇒ `z·x = yᵀs` is unsatisfiable ⇒ the ray proves infeasibility.
    // A strict gap past the feasibility tolerance guards against a touching-but-not-crossing pair.
    zx_min > ys_max + feas_tol || ys_min > zx_max + feas_tol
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

/// ρ-density switch for the projection: take the scatter path only while `|supp ρ| · DENSITY_DEN
/// ≤ m`, else the dense column sweep. Both paths are bit-identical (see [`RowView`]), so this is
/// **pure perf tuning**, not a numerics dial: the scatter does `O(T)` work plus an `O(T log T)`
/// sort (`T` = touched entries), which loses to the branch-predictable dense sweep once ρ's
/// support stops being sparse — e.g. `25fv47`, whose ρ comes back dense, stays on the sweep.
/// `8` (≤ 12.5% support) measured well on the hard tier; revisit with data, not vibes.
const DENSITY_DEN: usize = 8;

/// CSR row-view of `[A | −I]` for the hyper-sparse Devex projection (phase 2 of hyper-sparsity,
/// milestone-4-scope): `ptr[r]..ptr[r+1]` spans row `r`'s entries in the struct-of-arrays
/// `col`/`val`/`rank` (lp-data-layout — flat, contiguous, no per-row `Vec` headers). With it the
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

/// Build the CSR row-view of the `m`-row column store `cols`. One counting pass + one fill pass;
/// within a row, entries land in ascending column order, and each carries its within-column
/// storage rank (see [`RowView`]'s bit-stability contract).
fn build_row_view(cols: &[Vec<(usize, f64)>], m: usize) -> RowView {
    let nnz: usize = cols.iter().map(Vec::len).sum();
    let mut ptr = vec![0usize; m + 1];
    for col in cols {
        for &(r, _) in col {
            ptr[r + 1] += 1;
        }
    }
    for r in 0..m {
        ptr[r + 1] += ptr[r];
    }
    let mut col_idx = vec![0u32; nnz];
    let mut vals = vec![0.0f64; nnz];
    let mut ranks = vec![0u32; nnz];
    let mut next = ptr.clone();
    for (j, c) in cols.iter().enumerate() {
        let j32 = u32::try_from(j).expect("column index fits u32 (m, n < u32::MAX)");
        assert!(
            c.len() < (1 << RANK_BITS),
            "column nonzero count exceeds the scatter-key rank field"
        );
        for (rank, &(r, v)) in c.iter().enumerate() {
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
struct Solver<'a, B: Basis, P: Pricing, R: RatioTest> {
    lp: &'a Lp,
    opts: &'a Options,

    n: usize,    // structural variables
    m: usize,    // rows == logical variables
    ntot: usize, // n + m

    /// Internal (minimization) objective cost per variable, length `ntot`. Logical vars cost 0.
    /// This is `c` negated when the model sense is `Maximize`.
    cost: Vec<f64>,
    /// Lower/upper box per variable (structural then logical), length `ntot`.
    lo: Vec<f64>,
    hi: Vec<f64>,

    /// Column-wise nonzeros of `[A | −I]`. For structural `j`, the constraint coefficients; for
    /// logical `n+i`, a single `−1` in row `i`. Stored as `(row, value)` per variable.
    cols: Vec<Vec<(usize, f64)>>,

    /// `status[k]` — basic / nonbasic-at-bound. Length `ntot`.
    status: Vec<VarStatus>,
    /// The `m` basic variable indices, `basis[i]` is the variable basic in row `i`.
    basis: Vec<usize>,
    /// Current value of every variable, length `ntot` (kept consistent with the basis).
    x: Vec<f64>,

    /// The pluggable basis factorization (sparse LU / dense inverse), maintained across pivots
    /// (ADR 0002, basis-factorization).
    basis_fact: B,
    /// The pluggable entering-variable rule (Dantzig / Devex), maintaining its own per-pivot state
    /// (ADR 0002, pricing).
    pricer: P,
    /// The pluggable leaving-variable rule (Standard baseline) (ADR 0002, ratio-test).
    ratio: R,
    /// Per-row basic-variable value / box, length `m`; refilled each ratio test so the [`RatioView`]
    /// borrows contiguous slices indexed by basis row (vs the driver's per-variable arrays indexed
    /// by variable). Reused to avoid per-iteration allocation.
    basic_value_buf: Vec<f64>,
    basic_lower_buf: Vec<f64>,
    basic_upper_buf: Vec<f64>,
    /// Dense scratch RHS for FTRAN/BTRAN, length `m`; reused to avoid per-iteration allocation.
    rhs_buf: Vec<f64>,
    /// Dense scratch result for FTRAN/BTRAN, length `m`; reused likewise.
    out_buf: Vec<f64>,
    /// Reduced costs `d_k` for the pricer's [`PriceView`], length `ntot`; refilled each pricing.
    reduced_buf: Vec<f64>,
    /// Nonbasic-status view for the pricer, length `ntot`; `None` for basic, refilled each pricing.
    status_view: Vec<Option<pricing::NonbasicAt>>,

    /// Hyper-sparse working vectors for the Devex pivot-row solve (`ρ = e_rᵀ B⁻¹`): the unit RHS
    /// `e_row` and the BTRAN result `ρ`, both dual-form ([`SparseVec`]) and reused across pivots so
    /// the pivot-row BTRAN never allocates. `ρ` comes back hyper-sparse on the big LPs (its support
    /// is most of the projection's saving — hyper-sparsity).
    e_buf: SparseVec,
    rho_buf: SparseVec,
    /// Dense pivot-row scratch `α_j = ρᵀ a_j`, length `ntot`; reused and zeroed in `O(touched)` via
    /// [`alpha_touched`](Self::alpha_touched) so the projection never allocates or sweeps `ntot`.
    alpha_buf: Vec<f64>,
    /// CSR row-view of `[A | −I]` for the fully sparse projection (see [`RowView`]). Built only
    /// when the pricer asks for pivot rows (Devex) — Dantzig never pays for it.
    row_view: Option<RowView>,
    /// Scratch: the scatter's `(j·2^RANK_BITS + rank, ρ_r·a_rj)` pairs, sorted so each `α_j`'s
    /// products are summed in the dense sweep's exact (storage) order — bit-identical sums, not
    /// merely the same support. Reused so the projection never allocates.
    scatter_buf: Vec<(u64, f64)>,
    /// Scratch: every `α` position the previous scatter wrote. Zeroing exactly these before the
    /// next scatter keeps `alpha_buf` all-zero off the live support without an `O(ntot)` clear.
    alpha_touched: Vec<u32>,
    /// `alpha_buf` currently holds a full dense-sweep write (every entry live, no touched
    /// record), so the next scatter must clear it wholesale before relying on zeros-off-support.
    alpha_dense: bool,

    iters: u64,
    /// Wall-clock deadline derived from [`Options::time_limit`] at construction; `None` when no
    /// limit is set, so the common (unlimited) path never reads the clock. Checked by
    /// [`hit_resource_limit`](Self::hit_resource_limit) at the top of every simplex loop — one
    /// `Instant::now()` per *iteration* (an FTRAN/BTRAN dwarfs a clock read), never per inner step.
    deadline: Option<std::time::Instant>,
    /// How many times the **residual-triggered** refactorize fired (the `refactorize_if_drifted`
    /// path: entering-column FTRAN residual past `REFACTOR_RESIDUAL_TOL`). Diagnostics only —
    /// surfaced on [`Solution::residual_refactorizes`]. Distinct from eta-budget / singular-update /
    /// startup refactorizes, which are a different mechanism and are not counted here. Lets a gate
    /// assert the drift trigger *demonstrably fired* (issue #42) and feeds Forrest–Tomlin's
    /// refactorize-frequency telemetry.
    residual_refactorizes: u64,
    /// How many **eta-budget / singular-update** refactorizes fired (the post-pivot
    /// `!updated || needs_refactorize()` path). Surfaced on [`Solution::eta_budget_refactorizes`];
    /// this is the refactorize frequency Forrest–Tomlin cuts. Diagnostics only.
    eta_budget_refactorizes: u64,
    /// **Total** from-scratch factorizations, incremented inside [`Self::refactorize_basis`] so it
    /// catches every trigger (startup + residual + eta-budget) at the one choke point. Surfaced on
    /// [`Solution::refactorizes`]. Diagnostics only.
    refactorizes: u64,
    /// **LU-fill characterization (#495).** Peak `nnz(L) + nnz(U)` of the base factors over every
    /// refactorize this solve — the densest the ordering ever made the factors. With `lu_fill_sum`
    /// (their total) and `refactorizes` (their count) this gives the mean factor fill, the metric for
    /// the presolve-on densification (`ganges`/`25fv47`): a sparser reduced matrix that nonetheless
    /// factorizes denser. Sampled at the [`Self::refactorize_basis`] choke point; diagnostics only,
    /// bit-identical (read-only `Basis::base_lu_nnz`).
    lu_fill_peak: u64,
    /// Sum of base `nnz(L) + nnz(U)` over every refactorize this solve (see `lu_fill_peak`). Mean
    /// per-factor fill = `lu_fill_sum / refactorizes`. Diagnostics only.
    lu_fill_sum: u64,
    /// How many **x_B long-chain resyncs** fired — pivots where the eta chain entered the final
    /// `XB_RESYNC_MARGIN` steps before the budget and triggered a from-scratch basic-values resync
    /// (distinct from the periodic-64 path). Surfaced on [`Solution::xb_resyncs`]; lets a gate
    /// assert the #186 drift guard demonstrably fires on a budget-150 ill-conditioned solve.
    /// Diagnostics only.
    xb_resyncs: u64,
    /// **#322 basis repairs.** How many mid-solve singular refactorizes were *repaired* by
    /// rank-completion with logicals (rather than aborting the solve with `IterationLimit`): each is
    /// one singular event where [`Basis::dependent_rows`] returned a non-empty deterministic
    /// dependent set, the driver substituted the logical `−eᵣ` for each dependent basic column, and
    /// the confirming exact refactorize succeeded. Surfaced on [`Solution::singular_repairs`] so a
    /// gate can assert the repair path demonstrably fired on the `25fv47` dual+cap8 case. 0 on every
    /// solve that never goes singular. Diagnostics only.
    singular_repairs: u64,
    /// **#334** total DSE CHUZR **re-chooses** (the write-back-on-select rejections in
    /// [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated)): each is one extra
    /// leaving-row BTRAN. Perf's #338 found this is a per-pivot *storm* (≈83/iter on degen3 under DSE) —
    /// the real DSE per-pivot cost, separate from the degen3 *cycling* that #223 perturbation fixes.
    /// Surfaced so #334 can measure whether perturbation also tames the storm (rate ≤ 2/iter ⇒ DSE
    /// wall-positive) or only fixes the cycle (storm remains ⇒ DSE correct-but-not-winning). 0 off DSE.
    dse_rechooses: u64,
    /// **#22 DSE weight-rot guard** — how many exact whole-vector weight recomputes fired (each is `m`
    /// BTRANs). Driven by [`Options::dual_dse_recompute_interval`] in the measurement probe; later by the
    /// divergence trigger. `0` unless the guard is armed. Diagnostics only — pairs with
    /// [`dse_rechooses`](Self::dse_rechooses) to show the storm-vs-refresh tradeoff.
    dse_recomputes: u64,
    /// **#22 smart trigger** — the iteration index of the last exact weight recompute, for the
    /// periodic-reset layer (`iters - last_dse_recompute_iter ≥ period`). Reset on every recompute and on
    /// a fresh factorization. `0` unless [`Options::dual_dse_smart_refresh`] is armed.
    last_dse_recompute_iter: u64,
    /// **#22 smart trigger** — the worst weight-divergence ratio `max(updated/exact, exact/updated)`
    /// observed at CHUZR *this pivot* (computed free from the accept-threshold's `exact` vs `updated`).
    /// The dual loop fires a recompute when this exceeds [`DSE_DIVERGENCE_RATIO_MAX`]; reset to `1.0` at
    /// the start of each CHUZR. `1.0` (no divergence) unless [`Options::dual_dse_smart_refresh`] is armed.
    dse_max_divergence: f64,
    /// **#424 per-role density instrumentation (measure-first).** How many DSE leaving-row validation
    /// BTRANs (`btran_leaving_row` in [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated))
    /// fired across the solve — the unit-`e_p` storm role. Pairs with the two counters below to size
    /// the [[164-dse-hyper-sparse-per-role-density]] gap before any routing change. `0` off DSE.
    /// Observation only — never changes the solve. Gated behind `#[cfg(feature = "stats")]` (#532): the
    /// recording scan in [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated) is pure
    /// measurement and ran every CHUZR once #16 made dual+DSE the compiled default, so it compiles out
    /// of a default release build entirely.
    #[cfg(feature = "stats")]
    validation_btran_count: u64,
    /// **#424** running sum of the validation BTRAN **result support** (`rho_buf.index.len()`), so the
    /// mean result density is `validation_btran_support_sum / (validation_btran_count · m)`. Observation only.
    #[cfg(feature = "stats")]
    validation_btran_support_sum: u64,
    /// **#424** how many validation BTRANs had a result density **below [`K_HYPER_BTRAN`]** — i.e. their
    /// `ρ=B⁻ᵀe_p` result is sparse enough to route hyper-sparse, yet the shared `btran_density` EWMA may
    /// be forcing them dense. This is the lever-sizing number: a large fraction sparse-routable ⇒ the
    /// per-role estimator split (#364 step 2) is worth the math-gated pivot-order risk; near-zero ⇒ the
    /// hard-tier ρ is genuinely dense and the lever is a no-op there. Observation only.
    #[cfg(feature = "stats")]
    validation_btran_sparse_routable: u64,
    /// **#574 CHUZR scan-share probe** — how many times the O(m) leaving-row sweep
    /// ([`dual_choose_leaving`](Self::dual_choose_leaving)) ran across the solve. Each call visits every
    /// `i in 0..m`, so total row-visits are `chuzr_sweep_calls · m`; the ratio `chuzr_sweep_calls / iters`
    /// is the re-choose storm amplification (≥ 1, since the validated wrapper re-runs the sweep on each
    /// DSE write-back re-choose). This sizes whether an incremental infeasibility list (HiGHS
    /// `HEkkDualRHS`) would cut a measurable hard-tier scan — the prerequisite the #515 maps set before
    /// building that lever. Observation only — never changes the solve; gated behind
    /// `#[cfg(feature = "stats")]` so the recording compiles out of a default release build (the sweep
    /// runs every CHUZR under the dual+DSE carry, so a counter on it must not be always-on).
    #[cfg(feature = "stats")]
    chuzr_sweep_calls: u64,
    /// **#574 CHUZR scan-share probe — wall attribution.** Total nanoseconds spent inside the
    /// `dual_choose_leaving` O(m) sweep loop across the solve (one `Instant` pair per call). Divided by
    /// the solve wall it is the *fraction of wall* the leaving-row scan consumes — the decisive number
    /// the #515 maps ask for (is the scan a **material** hard-tier share post-#396?). The two clock reads
    /// per sweep are themselves measurement overhead, so this is gated with the counter and never ships.
    #[cfg(feature = "stats")]
    chuzr_sweep_nanos: u64,
    /// **#581 τ-tax wall attribution (feature `ftran-profile`).** Total nanoseconds spent in
    /// [`dse_form_tau`](Self::dse_form_tau) (the DSE `τ = B⁻¹ρ` FTRAN) across the solve. Divided by the
    /// solve wall it is the τ-FTRAN's *fraction of wall* — the prize-size the routing density profile
    /// can't give: a dense τ that is a small wall slice is not worth a #430-style reroute even where
    /// recoverable. Printed to stderr at solve end alongside the `ftran-profile` histogram.
    #[cfg(feature = "ftran-profile")]
    tau_ftran_nanos: u64,
    /// **#581 τ-tax wall attribution — the second DSE leg (feature `ftran-profile`).** Total nanoseconds
    /// spent in the **per-pivot CHUZR-validation BTRAN** (`btran_leaving_row` inside
    /// [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated)) — `ρ = B⁻ᵀe_p` + the exact
    /// `ρᵀρ`, the other half of the DSE per-pivot τ-tax alongside [`tau_ftran_nanos`](Self::tau_ftran_nanos).
    /// Breaking the ~2.96× per-pivot factor into its two DSE legs tells us which leg owns the tax (and
    /// whether either is a hyper-sparse-routable vs genuinely-dense cost). Printed at solve end.
    #[cfg(feature = "ftran-profile")]
    validation_btran_nanos: u64,
    /// **#140 BFRT** — total **bound flips** taken across the solve (boxed nonbasics moved to their
    /// opposite bound during the long-step ratio test). Surfaced on [`Solution::bound_flips`]; `0` when
    /// [`Options::bound_flip_ratio`] is off or on a 0 %-boxed instance (`degen3`/`25fv47`). With
    /// [`bound_flip_steps`](Self::bound_flip_steps) it gives the average flips-per-long-step, the
    /// mechanism signal for the iteration win on boxed LPs. Diagnostics only.
    bound_flips: u64,
    /// **#140 BFRT** — how many dual pivots took at least one bound flip (a genuine *long* step). The
    /// fraction `bound_flip_steps / iters` is the share of pivots BFRT lengthened; `bound_flips /
    /// bound_flip_steps` is the average flips folded into one CHUZR+pivot. Diagnostics only.
    bound_flip_steps: u64,
    /// Per-phase iteration/wall/refactorize breakdown (#274), recorded at the phase boundaries in
    /// [`run`](Self::run) — never touched per-iteration. Surfaced on [`Solution::phases`].
    phases: PhaseBreakdown,
    /// Farkas-ray **seed** (#141): set to `Some((row, sign))` when the dual loop concludes the primal
    /// is infeasible — the leaving row with no eligible entering variable, and the sign of the
    /// unbounded dual direction. The full ray `y = sign·B⁻ᵀ e_row` is reconstructed from this seed by
    /// one BTRAN in [`finish`](Self::finish), so the optimal path pays nothing (`dual-phase-1`).
    farkas_seed: Option<(usize, f64)>,

    /// **#223 anti-degeneracy cost perturbation**, length `ntot`, applied to `self.cost` before the
    /// dual phase-2 spine and stripped (`cost −= perturb`) at the cleanup boundary so the optimum is at
    /// the **true** costs. Empty (never allocated) unless [`Options::dual_perturb`] is on and the basis
    /// was not near-optimal at phase-2 entry. The directed sign (toward each variable's dual-feasible
    /// bound) keeps the perturbed problem dual-feasible while breaking degenerate ties (HiGHS
    /// `initialiseCost`); the strip-before-declare is mandatory (declaring on a perturbed basis is a
    /// false status — `#241`/`#267` cleanup family).
    perturb: Vec<f64>,

    /// **Dual steepest-edge** reference weights `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`, one per basis **row** `i` (length
    /// `m`) — the #139 edge norms the [`EdgeWeightMode::DualSteepestEdge`] leaving rule divides by.
    /// Empty (never allocated) under [`EdgeWeightMode::DualDantzig`], so Dantzig pays nothing. Reset to
    /// unit at every from-scratch refactorize (the logical basis `B=I` has exact unit norms, and a
    /// fresh factor has no eta chain for the cheap update to ride — `dual-driver-design`).
    dse_weight: Vec<f64>,
    /// **#513 positive-edge — per-row compatibility partition** (length `m`): `compatible[i] = true`
    /// when basic row `i`'s pivot is non-degenerate (`|wDual[i]| < `[`POSITIVE_EDGE_EPS_COMPAT`]) at the
    /// last refresh. Read O(1) per candidate by [`dual_choose_leaving`](Solver::dual_choose_leaving).
    /// Rebuilt on the [`POSITIVE_EDGE_CADENCE`] cadence (and on refactorize) by
    /// [`positive_edge_refresh`](Solver::positive_edge_refresh) from the aggregate FTRAN. **Empty unless
    /// [`Options::dual_positive_edge`] is armed**, so the base solve pays nothing. A stale partition
    /// between refreshes only ever picks a *different equally-valid* leaving row among DSE near-ties —
    /// never a wrong optimum (oracle-gated regardless).
    positive_edge_compatible: Vec<bool>,
    /// **#513 positive-edge — FTRAN result buffer** for the aggregate `wDual = B⁻¹(A_D·ρ)` (length `m`),
    /// reused across refreshes so the cadence rebuild never reallocates. Empty unless armed.
    positive_edge_w: Vec<f64>,
    /// **#513 positive-edge — FTRAN input scratch** for the row-space aggregate `A_D·ρ` (length `m`),
    /// cleared and refilled each refresh (#570 — hoisted out of the per-refresh `vec![0.0; m]`), reused
    /// across the [`POSITIVE_EDGE_CADENCE`] rebuilds so the aggregation never reallocates. Empty unless armed.
    positive_edge_agg: Vec<f64>,
    /// **#513 positive-edge — next pivot index at which to rebuild the partition** (the
    /// [`POSITIVE_EDGE_CADENCE`] cadence). A from-scratch refactorize sets this to `iters` so the next
    /// loop iteration rebuilds (jump-detection — `B⁻¹` changed wholesale). `0` (rebuild immediately) at
    /// startup. Only consulted when armed.
    positive_edge_next_refresh: u64,
    /// **#513 positive-edge — non-vacuity counter (surfaced on [`Solution::positive_edge_overrides`]).**
    /// How many CHUZR iterations the compatibility filter actually **overrode** the base pricer's leaving
    /// choice — preferred a compatible row over the plain DSE max. The same-optimum gate's non-vacuity
    /// arm asserts this is `> 0` on a degenerate instance so the gate cannot pass by the filter being a
    /// silent no-op. `0` unless armed (and `0` when the effective `psi ≥ 1`, the off-as-tie-break
    /// config). Maintained **unconditionally** (not behind a profiling feature) so the oracle test reads
    /// it in a plain `--release` build.
    positive_edge_overrides: u64,
    /// Scratch for the DSE column `τ = B⁻¹ρ` (one extra FTRAN per dual pivot), in dual form so the
    /// FTRAN can take the hyper-sparse path (its `.values` are dense-readable — `0` off the support —
    /// so the rank-1 sweep reads `τ[i]` directly). Reused so the weight update never allocates.
    dse_tau: SparseVec,
    /// True when a mid-solve `refactorize_basis` call returned `false` (the current basis columns
    /// are linearly dependent — the factorization cannot be rebuilt). Set in `refactorize_basis`,
    /// checked at the top of each simplex loop: a singular mid-solve refactorize is an unrecoverable
    /// failure for the current basis and causes the solve to exit with `IterationLimit` (#210).
    ///
    /// Distinct from the degenerate-pivot `apply_step` `false` (a zero-length step, which the primal
    /// Bland rule handles) and from the `update()`-returns-`false` singular-pivot path (which
    /// immediately triggers a refactorize, caught here too). The all-logical startup refactorize in
    /// `run()` is guarded by a hard `assert!` instead — `B = −I` is never singular.
    singular_basis: bool,
    /// **#16 bound-flip→cost-shift fallback.** Set by [`dual_phase1_bound_flip`](Self::dual_phase1_bound_flip)
    /// when its synthetic-bound subproblem fails to establish a dual-feasible handoff (a degenerate
    /// small/boxed pathology, not an instance property — see that method). The dispatch in
    /// [`run`](Self::run) checks this flag and, when set, re-runs the solve via the robust cost-shifting
    /// phase 1 (#141). `false` on any path that does not hit that pathology — so the bound-flip carry is
    /// unchanged wherever it works.
    bound_flip_phase1_fell_back: bool,
    /// **#14 safeguard.** True immediately after a from-scratch refactorize while the dual loop has
    /// taken **no** pivot since — i.e. the basic values / reduced costs the no-entering branch sees
    /// are exact, not eta-chain-drifted. The dual ratio test's "no eligible entering" is only allowed
    /// to *conclude* anything (declare Infeasible, or taboo and continue) on this fresh data; on
    /// drifted data it first forces a fresh refactorize and retries (`dual-infeasibility-declaration`).
    /// Cleared by any successful pivot (an `apply_step` adds an eta, so the basis is no longer fresh).
    dual_fresh_factors: bool,
    /// **#14 safeguard.** Leaving rows whose reconstructed Farkas ray **failed** the
    /// [`farkas_ray_is_valid`] infeasibility proof on the current fresh basis (HiGHS's
    /// `kFailedInfeasibilityProof` taboo). The dual leaving-row chooser skips these so a spurious
    /// no-entering can't be re-picked, and the solve continues on a different infeasible row. Length
    /// `m`, all `false` off the dual path; cleared on any successful pivot (the basis changed, so a
    /// prior pass's proof no longer applies).
    dual_taboo_rows: Vec<bool>,
    /// **#343 visited-basis taboo — the deterministic anti-cycling backstop.** Incremental,
    /// order-independent hash of the **basic column set** (`{ basis[i] }`), maintained in O(1) per
    /// pivot: XORing each column's [`column_hash`] in on entry and out on exit (XOR is self-inverse,
    /// so a swap is one `hash ^= h(leaving) ^ h(entering)`). A *set* hash, not a sequence hash — a
    /// revisited basis is the same set of basic columns regardless of which row each landed in, which
    /// is exactly the cycle signal. Seeded from the starting basis; rebuilt on every from-scratch
    /// refactorize ([`rehash_basis`](Self::rehash_basis)) so it can never drift from `basis`. `0` and
    /// unused off the dual path.
    dual_basis_hash: u64,
    /// **#343.** The set of basis-set hashes the dual loop has **visited** since the last clear
    /// (HiGHS `visited_basis_`). A prospective basis whose hash is already present has been seen
    /// before — a candidate cycle. Wiped on every from-scratch refactorize / phase change (the eta
    /// chain that produced those bases is gone), bounding its size and matching HiGHS's
    /// `clearBadBasisChange`. Empty and unused off the dual path.
    dual_visited_bases: std::collections::HashSet<u64>,
    /// **#343.** The iteration at which the dual loop last *detected a revisited basis*. A lone
    /// revisit is tolerated (it can be a benign degenerate touch); only a revisit on the **immediately
    /// following** iteration (`iters == dual_last_cycle_iter + 1`) is treated as a live cycle and trips
    /// the taboo — HiGHS's `previous_iteration_cycling_detected + 1` discriminator that separates a
    /// converging degenerate solve (occasional revisits) from a storming one (back-to-back revisits).
    /// `None` until the first revisit.
    dual_last_cycle_iter: Option<u64>,
    /// **#343.** The cycle-breaking taboo mask: rows the visited-basis detector has flagged this pass
    /// as part of a live cycle. Skipped by [`dual_choose_leaving`](Self::dual_choose_leaving) alongside
    /// the #14 [`dual_taboo_rows`](Self::dual_taboo_rows) so the offending leaving row cannot be
    /// re-selected — forcing the pricer onto a different row and breaking the cycle. Distinct from the
    /// #14 mask (which tracks spurious Farkas rays and is cleared on refactorize): the cycle taboo is
    /// set *after* the forced refactorize so it survives it, then cleared on the next committed pivot
    /// (a one-iteration mask, HiGHS's `clearBadBasisChangeTabooFlag`). Length `m`, all `false` off the
    /// dual path.
    dual_cycle_taboo: Vec<bool>,
    /// **#343 diagnostic.** How many times the visited-basis detector tripped (a live cycle detected
    /// ⇒ row tabooed + forced refactorize). Surfaced on [`Solution::dual_cycle_breaks`]; a gate asserts
    /// it stays `0` on a non-degenerate solve and fires on `degen3`/`greenbea` under DSE. Diagnostics
    /// only — it never changes the optimum, only whether the loop escapes a cycle deterministically.
    dual_cycle_breaks: u64,
    /// **#50: maintained dual reduced costs** `d̄_k = c_k − yᵀ a_k`, length `ntot` (empty off the
    /// dual path — the primal never reads it). Instead of recomputing the duals `y = B⁻ᵀ c_B` by a
    /// **dense** cost-BTRAN every dual iteration (dense input `c_B`, so hyper-sparsity can't help),
    /// the dual loop updates `d̄` per pivot from the pivotal row it already computed for the ratio
    /// test: `delta = d̄_q/α_pq`, `d̄_j ← d̄_j − delta·α_pj`, `d̄_q = 0`, `d̄_leaving = −delta`
    /// (exact for basic `j`: their `α_pj` is 0 by `B⁻¹a_j = e_i`). Maintained values accumulate
    /// round-off across an eta chain, so they are recomputed **fresh at every from-scratch
    /// refactorize** ([`dual_d_valid`](Self::dual_d_valid)) — the same drift policy as `x_B`, and
    /// what keeps the #14 fresh-data contract intact (a post-refactorize retry re-prices on exact
    /// reduced costs).
    dual_d: Vec<f64>,
    /// False whenever [`dual_d`](Self::dual_d) may be stale (startup, or any from-scratch
    /// refactorize since the last recompute); the dual loop recomputes-and-sets at its top.
    dual_d_valid: bool,
}

impl<'a, B: Basis, P: Pricing, R: RatioTest> Solver<'a, B, P, R> {
    fn new(lp: &'a Lp, opts: &'a Options, mut basis_fact: B, mut pricer: P, ratio: R) -> Self {
        let n = lp.num_cols();
        let m = lp.num_rows();
        let ntot = n + m;
        pricer.reset(ntot);
        // #663: thread the opt-in column-scatter U-back-solve into the factorization (no-op for any
        // factorization but `SparseLu`; default off so the shipped path is byte-for-byte unchanged).
        basis_fact.set_u_back_colscatter(opts.u_back_colscatter);

        // DSE is a dual-only leaving rule; the weights/scratch are allocated only when both the dual
        // driver and steepest-edge are selected, so every other path (the primal default, dual+Dantzig)
        // carries no DSE state and pays neither the storage nor the extra per-pivot FTRAN.
        let dse_enabled =
            opts.driver == Driver::Dual && opts.edge_weight == EdgeWeightMode::DualSteepestEdge;
        // #513 positive-edge is a dual leaving-row filter; meaningful only under the dual driver.
        // Allocating the `w` buffer only when armed keeps the base solve byte-for-byte unchanged.
        let positive_edge_enabled = opts.driver == Driver::Dual && opts.dual_positive_edge;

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

        // Column store for `[A | −I]`.
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ntot];
        for (j, col) in cols[..n].iter_mut().enumerate() {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                col.push((lp.row_idx[k], lp.val[k]));
            }
        }
        for i in 0..m {
            cols[n + i].push((i, -1.0));
        }

        // Start with the all-logical basis: structural columns nonbasic at a bound, the `m`
        // logical columns basic (one per row). The basic logicals MUST be marked `Basic` so the
        // nonbasic-only passes (`init_nonbasic_at_bounds`, `recompute_basic_values`) skip them —
        // otherwise a basic logical is double-counted as a nonbasic at its bound and the basic
        // values come out wrong (the augmented RHS picks up a phantom `−1·lo` term).
        let mut status = vec![VarStatus::Nonbasic(NonbasicAt::Lower); ntot];
        for i in 0..m {
            status[n + i] = VarStatus::Basic;
        }

        // The CSR row-view costs O(nnz) once and only pays off in the pivot-row projection, so
        // build it only for pivot-row pricers (Devex); Dantzig solves carry no row-view at all.
        let row_view = pricer.needs_pivot_row().then(|| build_row_view(&cols, m));

        Self {
            lp,
            opts,
            n,
            m,
            ntot,
            cost,
            lo,
            hi,
            cols,
            status,
            basis: (n..ntot).collect(), // start with the all-logical basis
            x: vec![0.0; ntot],
            basis_fact,
            pricer,
            ratio,
            basic_value_buf: vec![0.0; m],
            basic_lower_buf: vec![0.0; m],
            basic_upper_buf: vec![0.0; m],
            rhs_buf: vec![0.0; m],
            out_buf: vec![0.0; m],
            reduced_buf: vec![0.0; ntot],
            status_view: vec![None; ntot],
            e_buf: SparseVec::zeros(m),
            rho_buf: SparseVec::zeros(m),
            alpha_buf: vec![0.0; ntot],
            row_view,
            scatter_buf: Vec::new(),
            alpha_touched: Vec::new(),
            alpha_dense: false,
            iters: 0,
            deadline: opts
                .time_limit
                .map(|secs| std::time::Instant::now() + std::time::Duration::from_secs_f64(secs)),
            residual_refactorizes: 0,
            eta_budget_refactorizes: 0,
            refactorizes: 0,
            lu_fill_peak: 0,
            lu_fill_sum: 0,
            xb_resyncs: 0,
            singular_repairs: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            last_dse_recompute_iter: 0,
            dse_max_divergence: 1.0,
            #[cfg(feature = "stats")]
            validation_btran_count: 0,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: 0,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: 0,
            #[cfg(feature = "ftran-profile")]
            tau_ftran_nanos: 0,
            #[cfg(feature = "ftran-profile")]
            validation_btran_nanos: 0,
            bound_flips: 0,
            bound_flip_steps: 0,
            farkas_seed: None,
            perturb: Vec::new(),
            // DSE weights are dual-only and row-indexed; allocate (to unit) only when the dual driver
            // runs steepest-edge, so Dantzig — primal or dual — pays neither the storage nor the FTRAN.
            dse_weight: if dse_enabled {
                vec![1.0; m]
            } else {
                Vec::new()
            },
            dse_tau: SparseVec::zeros(if dse_enabled { m } else { 0 }),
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
            singular_basis: false,
            bound_flip_phase1_fell_back: false,
            dual_fresh_factors: false,
            dual_taboo_rows: vec![false; m],
            // #343 visited-basis taboo: dual-only anti-cycling state. The hash is seeded from the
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
            // #50: the maintained reduced costs exist only for the dual loop; the primal pays
            // neither the memory nor the per-refactorize recompute.
            dual_d: if opts.driver == Driver::Dual {
                vec![0.0; ntot]
            } else {
                Vec::new()
            },
            dual_d_valid: false,
            phases: PhaseBreakdown::default(),
        }
    }

    /// True when the solve has exhausted a resource cap: the [`Options::max_iters`] iteration cap
    /// or the [`Options::time_limit`] wall-clock deadline (#342). Both exit with
    /// [`Status::IterationLimit`] — "cap hit, no answer", never a false status. The clock is read
    /// only when a deadline is armed (`None` short-circuits), and only once per simplex iteration
    /// (the loop tops), so the unlimited path pays one branch.
    fn hit_resource_limit(&self) -> bool {
        self.iters >= self.opts.max_iters
            || self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
    }

    /// Snapshot the counters a phase boundary needs: `(iters, refactorizes, start)`. Paired with
    /// [`phase_delta`](Self::phase_delta) around each phase call in [`run`](Self::run) (#274).
    fn phase_snap(&self) -> (u64, u64, std::time::Instant) {
        (self.iters, self.refactorizes, std::time::Instant::now())
    }

    /// The [`PhaseStats`] accumulated since the matching [`phase_snap`](Self::phase_snap).
    fn phase_delta(&self, snap: (u64, u64, std::time::Instant)) -> PhaseStats {
        PhaseStats {
            iters: self.iters - snap.0,
            wall_secs: snap.2.elapsed().as_secs_f64(),
            refactorizes: self.refactorizes - snap.1,
        }
    }

    /// Drive the solve and package the result in the model's original sense.
    fn run(mut self) -> Solution {
        // Trivial model (no rows): the optimum is each variable pushed to its best finite bound.
        if self.m == 0 {
            return self.solve_no_rows();
        }

        // Factorize the all-logical starting basis (`B = −I`) before the first solve. The
        // all-logical `B = −I` is never singular, so `singular_basis` can only be set here by a
        // code bug (e.g. a column that lacks its own slack entry). Treat that as a hard failure.
        self.refactorize_basis();
        assert!(
            !self.singular_basis,
            "startup refactorize on the all-logical basis (B = −I) returned singular — \
             this is a code bug: the logical basis is always nonsingular"
        );

        // Park every nonbasic structural/logical variable at a finite bound (or 0 if free), then
        // set the basic logicals to satisfy `A x − I s = 0`.
        self.init_nonbasic_at_bounds();
        self.recompute_basic_values();

        // Dual driver (#131): keep the basis dual-feasible and drive out primal infeasibility. The
        // cold all-logical basis is generally **not** dual-feasible, so dual **phase 1** (#141) first
        // makes it dual-feasible by cost-shifting (`dual-phase-1`); then the phase-2 spine (#137)
        // drives out primal infeasibility. After phase 2 reaches the *shifted* optimum (a
        // primal-feasible basis) the shift is removed and a short primal phase 2 re-optimizes under the
        // true costs — the clean handoff. (Warm starts skip phase 1; the parent basis is already
        // dual-feasible — the B&B hot path, a later sub-issue.)
        if self.opts.driver == Driver::Dual {
            // Bound-flip phase 1 (#267): the dual reaches dual feasibility on a synthetic-bound
            // subproblem with its own pivots — no cost shift, so no post-handoff primal cleanup. It
            // runs the phase-2 spine internally (on the synthetic problem) before restoring the true
            // bounds and returns the *true-problem* status directly.
            if self.opts.dual_phase1 == DualPhase1::BoundFlip {
                let snap = self.phase_snap();
                let status = self.dual_phase1_bound_flip();
                self.phases.phase1 = self.phase_delta(snap);
                // #16 robustness fallback: if the synthetic-bound subproblem could not establish a
                // dual-feasible handoff (a degenerate small/boxed pathology — never on the broad-9, see
                // `dual_phase1_bound_flip`), re-run this solve via the robust cost-shifting phase 1
                // instead of surfacing a false IterationLimit. Reset the cold all-logical basis
                // (refactorize + re-seat) so the cost-shift path starts clean, then fall through to it.
                if self.bound_flip_phase1_fell_back {
                    self.refactorize_basis();
                    assert!(
                        !self.singular_basis,
                        "cost-shift fallback: the all-logical basis (B = -I) is never singular"
                    );
                    self.init_nonbasic_at_bounds();
                    self.recompute_basic_values();
                    // fall through to the cost-shifting phase-1 path below.
                } else {
                    // `phase1_bound_flip` may conclude on the synthetic subproblem (unbounded ⇒ a free
                    // var stays dual-infeasible at true costs ⇒ primal unbounded; iteration limit; or a
                    // singular mid-solve). A conclusive status stands; on a dual-feasible handoff it runs
                    // the true-bounds phase-2 spine itself and returns its status.
                    return self.finish(status);
                }
            }
            let snap = self.phase_snap();
            let shift = self.dual_phase1();
            self.phases.phase1 = self.phase_delta(snap);
            // #223: perturb the (shifted) costs toward dual feasibility to break degeneracy — only when
            // the basis is not near-optimal. The maintained reduced costs (if any) are recomputed at the
            // phase-2 loop top, so the perturbed costs are picked up there.
            let perturbed = self.dual_apply_perturbation();
            if perturbed {
                self.dual_d_valid = false;
            }
            let snap = self.phase_snap();
            let status = self.dual_phase2();
            self.phases.dual_loop = self.phase_delta(snap);
            // A conclusive non-optimal status (infeasible / iteration limit) stands — but the
            // perturbation MUST be stripped first (declaring on a perturbed basis is a false status,
            // #241/#267 strip-before-declare). The shift strip is harmless on a non-Optimal exit; the
            // perturbation strip is mandatory.
            if status != Status::Optimal {
                self.dual_strip_perturbation();
                return self.finish(status);
            }
            // Remove the phase-1 cost shift **and** the #223 perturbation, then re-optimize at the true
            // costs from the now primal-feasible basis. With neither shift nor perturbation this is a
            // no-op handoff; otherwise the primal finishes in a few cleanup pivots (the basis is already
            // primal-feasible — for perturbation the cleanup removes the small directed dual
            // infeasibilities the strip exposes, mirroring HiGHS `cleanup()`).
            let had_shift = shift.iter().any(|&s| s != 0.0);
            if had_shift {
                for (c, s) in self.cost.iter_mut().zip(&shift) {
                    *c -= s;
                }
            }
            self.dual_strip_perturbation();
            if had_shift || perturbed {
                let snap = self.phase_snap();
                let status = self.phase2();
                self.phases.primal2 = self.phase_delta(snap);
                return self.finish(status);
            }
            return self.finish(status);
        }

        // Phase 1: minimize the sum of bound infeasibilities until primal feasible.
        let snap = self.phase_snap();
        let early = self.phase1();
        self.phases.phase1 = self.phase_delta(snap);
        if let Some(status) = early {
            return self.finish(status);
        }
        // Phase 2: optimize the true objective from a feasible basis.
        let snap = self.phase_snap();
        let status = self.phase2();
        self.phases.primal2 = self.phase_delta(snap);
        self.finish(status)
    }

    /// No-constraint model: optimize each variable independently within its box.
    fn solve_no_rows(&self) -> Solution {
        let mut x = vec![0.0; self.n];
        for j in 0..self.n {
            let c = self.cost[j];
            // Internal sense is minimization.
            if c > 0.0 {
                if self.lo[j].is_infinite() {
                    return self.unbounded(x);
                }
                x[j] = self.lo[j];
            } else if c < 0.0 {
                if self.hi[j].is_infinite() {
                    return self.unbounded(x);
                }
                x[j] = self.hi[j];
            } else {
                // Zero cost: any feasible value; prefer a finite bound, else 0.
                x[j] = if self.lo[j].is_finite() {
                    self.lo[j]
                } else if self.hi[j].is_finite() {
                    self.hi[j]
                } else {
                    0.0
                };
            }
        }
        let objective = self.report_objective(&x);
        Solution {
            status: Status::Optimal,
            objective,
            x,
            iters: 0,
            residual_refactorizes: 0,
            eta_budget_refactorizes: 0,
            refactorizes: 0,
            lu_fill_peak: 0,
            lu_fill_sum: 0,
            xb_resyncs: 0,
            singular_repairs: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            positive_edge_overrides: 0,
            #[cfg(feature = "stats")]
            validation_btran_count: 0,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: 0,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: 0,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: 0,
            dual_cycle_breaks: 0,
            bound_flips: 0,
            bound_flip_steps: 0,
            farkas_ray: None,
            phases: PhaseBreakdown::default(),
            // No-rows shortcut never builds a basis or runs DSE (#196 HOOK 2).
            dse_weights: None,
            basic_vars: Vec::new(),
        }
    }

    fn unbounded(&self, x: Vec<f64>) -> Solution {
        Solution {
            status: Status::Unbounded,
            objective: f64::NAN,
            x,
            iters: self.iters,
            residual_refactorizes: self.residual_refactorizes,
            eta_budget_refactorizes: self.eta_budget_refactorizes,
            refactorizes: self.refactorizes,
            lu_fill_peak: self.lu_fill_peak,
            lu_fill_sum: self.lu_fill_sum,
            xb_resyncs: self.xb_resyncs,
            singular_repairs: self.singular_repairs,
            dse_rechooses: self.dse_rechooses,
            dse_recomputes: self.dse_recomputes,
            positive_edge_overrides: self.positive_edge_overrides,
            #[cfg(feature = "stats")]
            validation_btran_count: self.validation_btran_count,
            #[cfg(feature = "stats")]
            validation_btran_support_sum: self.validation_btran_support_sum,
            #[cfg(feature = "stats")]
            validation_btran_sparse_routable: self.validation_btran_sparse_routable,
            #[cfg(feature = "stats")]
            chuzr_sweep_calls: self.chuzr_sweep_calls,
            #[cfg(feature = "stats")]
            chuzr_sweep_nanos: self.chuzr_sweep_nanos,
            dual_cycle_breaks: self.dual_cycle_breaks,
            bound_flips: self.bound_flips,
            bound_flip_steps: self.bound_flip_steps,
            farkas_ray: None,
            phases: self.phases,
            // #196 HOOK 2: this early-unbounded path never runs DSE; expose the basis it had.
            dse_weights: None,
            basic_vars: self.basis.clone(),
        }
    }

    /// Place each nonbasic variable at a finite bound, preferring the lower bound; a free variable
    /// (both bounds infinite) is parked at 0.
    fn init_nonbasic_at_bounds(&mut self) {
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let at = if self.lo[k].is_finite() {
                    NonbasicAt::Lower
                } else if self.hi[k].is_finite() {
                    NonbasicAt::Upper
                } else {
                    NonbasicAt::Zero
                };
                self.status[k] = VarStatus::Nonbasic(at);
                self.x[k] = self.nonbasic_value(k, at);
            }
        }
    }

    fn nonbasic_value(&self, k: usize, at: NonbasicAt) -> f64 {
        match at {
            NonbasicAt::Lower => self.lo[k],
            NonbasicAt::Upper => self.hi[k],
            NonbasicAt::Zero => 0.0,
        }
    }

    /// Recompute the basic variables' values so that `A x − I s = 0` given the nonbasic values.
    /// `x_B = B⁻¹ (−N x_N)` (an FTRAN), where `N x_N` is the contribution of the nonbasic columns
    /// to each row.
    fn recompute_basic_values(&mut self) {
        // rhs_i = − Σ_{k nonbasic} a_{i,k} x_k   (the augmented system's RHS is 0)
        self.rhs_buf.iter_mut().for_each(|r| *r = 0.0);
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let xk = self.x[k];
                if xk != 0.0 {
                    for &(row, val) in &self.cols[k] {
                        self.rhs_buf[row] -= val * xk;
                    }
                }
            }
        }
        self.basis_fact.ftran(&self.rhs_buf, &mut self.out_buf);
        for i in 0..self.m {
            self.x[self.basis[i]] = self.out_buf[i];
        }
    }

    /// Rebuild the basis factorization from the current `basis[i]` columns of `[A | −I]`. Used at
    /// startup and whenever the factorization asks to refactorize (eta budget / accuracy) or an
    /// update reports a singular pivot.
    fn refactorize_basis(&mut self) {
        let view = BasisView {
            cols: &self.cols,
            basis: &self.basis,
        };
        let ok = self.basis_fact.refactorize(&view);
        if !ok {
            // Mid-solve singular basis (#210): a rank-deficient basis the LU cannot factor. The
            // **#322 exact-retry** lives *inside* `refactorize` (a capped-Markowitz false singular
            // already retried with exact search), so reaching here means the basis is singular under
            // **exact** factorization too. **#322 basis repair**: rather than abort, complete the rank
            // by substituting the logical `−eᵣ` for each dependent basic column and re-factorize. If
            // the repair succeeds the solve continues from a full-rank basis (a different, valid
            // vertex); only a genuinely unrepairable singular sets `singular_basis` and stops the
            // loops (they check it at their top and exit with `IterationLimit`).
            if !self.repair_singular_basis() {
                self.singular_basis = true;
                return;
            }
            // Repaired: the nonbasic structurals we evicted moved to their bounds, so the basic
            // values are stale — restore `A x − I s = 0` against the new (full-rank) factors before
            // the common post-refactorize bookkeeping below.
            self.singular_repairs += 1;
            self.recompute_basic_values();
        }
        // Single choke point for every from-scratch factorization (startup, residual-drift, and
        // eta-budget / singular-update), so this is the true total regardless of trigger.
        self.refactorizes += 1;
        // LU-fill characterization (#495): sample the fresh base-factor nnz here — the one place
        // every from-scratch factor passes — and track its peak + running total. Read-only; the
        // shipped path is byte-for-byte unchanged.
        let fill = self.basis_fact.base_lu_nnz() as u64;
        self.lu_fill_peak = self.lu_fill_peak.max(fill);
        self.lu_fill_sum += fill;
        // A fresh factor is the natural point to discard accumulated ratio-test tolerance drift: any
        // EXPAND working tolerance built up against the old factor no longer applies (no-op otherwise).
        self.ratio.reset();
        // DSE weights. A refactorize rebuilds the factorization of the *same* basis `B`, so the absolute
        // norms `wᵢ = ‖B⁻ᵀeᵢ‖²` are mathematically unchanged. By default (lazy write-back only) the
        // weights are left untouched — the per-iteration CHUZR write-back-on-select is the whole drift
        // control. But under the **#22 smart guard** ([`Options::dual_dse_smart_refresh`]) this is layer 3
        // of HiGHS's weight-accuracy schedule: a from-scratch factor is the cheapest point to refresh the
        // *whole* vector to exact (the fresh factors make each `eᵢ`-BTRAN accurate, and the rebuild
        // already paid the from-scratch cost), discarding the Forrest–Goldfarb round-off the recurrence
        // has accumulated. The per-pivot divergence/periodic layers (1,2) live in the dual loop; this is
        // the refactorize layer. `last_dse_recompute_iter` is reset so the periodic floor counts from here.
        if self.opts.dual_dse_smart_refresh && !self.dse_weight.is_empty() {
            self.recompute_dse_weights();
            self.dse_recomputes += 1;
            self.last_dse_recompute_iter = self.iters;
        }
        // #14 safeguard: the basic values / reduced costs are now exact (no eta-chain drift), so the
        // dual no-entering branch may assess infeasibility against them. Cleared again by the first
        // pivot (`dual_phase2`). Any stale taboos belong to a different (now-replaced) factorization.
        self.dual_fresh_factors = true;
        self.dual_taboo_rows.iter_mut().for_each(|t| *t = false);
        // #343 visited-basis taboo: the eta chain that produced the visited bases is gone, so the
        // visited set is wiped (HiGHS `clearBadBasisChange` on refactorize), bounding its size. A plain
        // refactorize keeps the same basis *set* (only the factor is rebuilt), but a #322 singular
        // repair above *does* substitute logicals — either way `rehash_basis` re-derives the hash from
        // the (possibly repaired) `self.basis`, keeping it trivially in lock-step and absorbing both the
        // repair and the cycle-break's own forced refactorize. The cycle-taboo mask (`dual_cycle_taboo`)
        // is **not** touched here: the cycle break sets it *after* this call so it survives the forced
        // refactorize and masks the next CHUZR.
        if !self.dual_visited_bases.is_empty() {
            self.dual_visited_bases.clear();
        }
        self.rehash_basis();
        // #50: maintained reduced costs were accumulated through the now-discarded eta chain;
        // recompute them fresh against the new factors (done lazily at the dual loop's top, so
        // primal-driver refactorizes pay nothing here).
        self.dual_d_valid = false;
        // #513 positive-edge jump-detection: B⁻¹ changed wholesale, so the compatibility partition (a
        // B⁻¹·aggregate FTRAN) is stale — force a rebuild on the next dual-loop iteration (which first
        // recomputes the reduced costs the rebuild's degenerate set needs). `iters` ≤ next ⇒ "rebuild
        // now"; no-op off the armed dual path.
        self.positive_edge_next_refresh = self.iters;
    }

    /// **#343.** Recompute [`dual_basis_hash`](Self::dual_basis_hash) from scratch as the XOR of every
    /// basic column's [`column_hash`]. The incremental per-pivot `^=` keeps the hash current cheaply;
    /// this O(m) rebuild re-establishes the `hash == XOR over basis` invariant at the points where the
    /// basis is (re)established wholesale — dual-loop entry and every from-scratch refactorize — so the
    /// incremental path can never drift the hash away from `self.basis`. Cheap and dual-only (off the
    /// dual path `dual_cycle_taboo` is empty and the visited set is never consulted, so the hash is dead
    /// state, but the rebuild is a handful of XORs and not worth gating).
    fn rehash_basis(&mut self) {
        let mut h = 0u64;
        for &b in &self.basis {
            h ^= column_hash(b);
        }
        self.dual_basis_hash = h;
    }

    /// **#322 basis repair — rank-completion with logicals.** Called when a from-scratch refactorize
    /// reports the current basis singular (under *exact* factorization, the genuine case). Restore
    /// full rank by replacing each dependent basic column with the logical (slack) `−eᵣ` of its row,
    /// then re-factorize. Returns `true` iff the repaired basis factors — leaving `self.basis_fact`
    /// holding that factorization, the evicted structurals parked at a bound, and the substituted
    /// logicals marked basic (the caller restores `x_B` and runs the post-refactorize bookkeeping).
    ///
    /// The dependent set comes from [`Basis::dependent_rows`], which runs the deterministic **exact**
    /// elimination and rank-completes *in one pass* — so this is a true rank-`k` completion, not the
    /// one-row-at-a-time cascade the capped re-factorize produced (`2026-06-12-basis-repair-322`
    /// "Mechanism A"). Each logical `−eᵣ` is a unit column with its only nonzero in the very row the
    /// elimination could not pivot, so substituting it is guaranteed to supply the missing pivot —
    /// provided that logical is not *already* basic (then its slack cannot be re-added and the
    /// deficiency is not this-logical-repairable: we decline and let the caller stop safely). The
    /// confirming refactorize is the proof the completion worked; if it still reports singular (a
    /// deficiency no single round of own-row logicals covers) we decline rather than loop.
    fn repair_singular_basis(&mut self) -> bool {
        let view = BasisView {
            cols: &self.cols,
            basis: &self.basis,
        };
        let pivots = self.basis_fact.dependent_pivots(&view);
        if pivots.is_empty() {
            // No dependent set (a factorization with no singularity analysis, or a false singular the
            // exact pass actually factors) — nothing to substitute. Decline; the caller stops safely.
            return false;
        }
        for &(position, row) in &pivots {
            let logical = self.n + row; // the slack `−e_row` that pivots the missing row
            // The repair logical must be free to enter: if it is already basic (it already spans), the
            // deficiency is not repairable by adding it. Decline and let the caller stop safely.
            if matches!(self.status[logical], VarStatus::Basic) {
                return false;
            }
            // Evict the redundant structural at this basis position to a finite bound (free → 0),
            // exactly as a nonbasic is parked at the cold start, and install the logical in its place.
            let evicted = self.basis[position];
            let at = if self.lo[evicted].is_finite() {
                NonbasicAt::Lower
            } else if self.hi[evicted].is_finite() {
                NonbasicAt::Upper
            } else {
                NonbasicAt::Zero
            };
            self.status[evicted] = VarStatus::Nonbasic(at);
            self.x[evicted] = self.nonbasic_value(evicted, at);
            self.basis[position] = logical;
            self.status[logical] = VarStatus::Basic;
        }
        // Re-factorize the completed basis. `refactorize` runs the configured Markowitz search (cap8
        // retries exact on a singular), so a clean factor here confirms the rank completion.
        let view = BasisView {
            cols: &self.cols,
            basis: &self.basis,
        };
        if !self.basis_fact.refactorize(&view) {
            return false;
        }
        // The basis changed (not merely re-factored), so the row edge-norms `wᵢ = ‖B⁻ᵀeᵢ‖²` no longer
        // describe it. Reset DSE weights to unit (the exact norm of the substituted logical rows, and
        // a safe restart elsewhere); the lazy CHUZR write-back re-tightens them as the dual proceeds.
        if !self.dse_weight.is_empty() {
            self.dse_weight.iter_mut().for_each(|w| *w = 1.0);
        }
        true
    }

    // --- Phase 1: minimize bound infeasibility ---------------------------------------------

    /// Drive the basis to primal feasibility. Returns `Some(status)` if the problem is proven
    /// infeasible or hits the iteration cap; `None` once a feasible basis is reached.
    fn phase1(&mut self) -> Option<Status> {
        loop {
            // `primal_infeasibility` already measures each violation against the relative bar
            // (`bound_violation_tol`); a strictly-positive sum means some variable is still violating
            // beyond its own tolerance. Comparing the relative sum to a bare `feas` would re-introduce
            // the absolute bar #33 fixes, so terminate as soon as the (already relatively-screened)
            // sum is zero.
            if self.singular_basis {
                return Some(Status::IterationLimit); // mid-solve singular refactorize (#210)
            }
            if self.primal_infeasibility() <= 0.0 {
                return None; // feasible — hand off to phase 2
            }
            if self.hit_resource_limit() {
                return Some(Status::IterationLimit);
            }

            // Phase-1 cost: +1 for each basic var above its upper bound, −1 for each below its
            // lower bound, 0 otherwise. Duals price the entering variable against this objective.
            // The same relative bar as the termination test, so a variable the loop prices as
            // infeasible is exactly one the termination test still counts (no oscillation at the
            // tolerance boundary).
            let mut phase1_cost = vec![0.0; self.ntot];
            for i in 0..self.m {
                let b = self.basis[i];
                let tol = self.bound_violation_tol(self.x[b], self.lo[b], self.hi[b]);
                if self.x[b] > self.hi[b] + tol {
                    phase1_cost[b] = 1.0;
                } else if self.x[b] < self.lo[b] - tol {
                    phase1_cost[b] = -1.0;
                }
            }

            let y = self.btran(&phase1_cost);
            let Some((q, dir)) = self.price(&phase1_cost, &y) else {
                // No improving direction, but the basis may be eta-chain-drifted: the reduced-cost
                // scan can spuriously find no entering on stale factors (#241, the primal mirror of
                // the dual #14 safeguard). Never declare Infeasible off a non-fresh basis — refactorize
                // and retry; only conclude on exact, freshly-factorized data.
                match self.phase1_handle_no_progress() {
                    Some(status) => return Some(status),
                    None => continue, // refactorized → re-price on fresh data (no iteration consumed)
                }
            };

            let col = self.ftran_col(q);
            let col = self.refactorize_if_drifted(q, col);
            if self.singular_basis {
                return Some(Status::IterationLimit); // mid-solve singular refactorize (#210)
            }
            if !self.phase1_step(q, dir, &col) {
                // Could not make progress (no blocking var and infeasibility cannot fall). On a drifted
                // basis this can be a spurious ratio-test failure, so apply the same fresh-factors gate
                // before concluding infeasible (#241).
                match self.phase1_handle_no_progress() {
                    Some(status) => return Some(status),
                    None => continue, // refactorized → retry on fresh data
                }
            }
            self.iters += 1;
        }
    }

    /// **#241 safeguard — primal phase-1 "no progress / no entering".** The primal mirror of the dual
    /// [`dual_handle_no_entering`](Self::dual_handle_no_entering) (#14): never declare `Infeasible`
    /// off a drifted basis. The phase-1 "no improving entering" / "ratio test cannot reduce
    /// infeasibility" signal is only trustworthy on **fresh, from-scratch factors** — an over-long eta
    /// chain can make the reduced-cost scan or the ratio test spuriously stall on a genuinely feasible
    /// LP (the false-`Infeasible` lottery, #241). Returns:
    /// - `None` ⇒ the loop should `continue` — the factors were drifted, so we refactorized, resynced
    ///   the basic values, and the next loop turn re-prices on exact data (the stall often dissolves).
    /// - `Some(Status::Infeasible)` ⇒ on **fresh** factors (`eta_count() == 0`) the phase-1 objective
    ///   is still at a minimum with residual infeasibility — the genuine certificate (the phase-1 LP's
    ///   optimum is strictly positive ⇒ no feasible point for the original).
    /// - `Some(Status::IterationLimit)` ⇒ a singular mid-solve refactorize (#210) — exit safely.
    ///
    /// HiGHS's pillars 1+2 (read the verdict only off a fresh `rebuild()` with `update_count == 0`)
    /// map to the `eta_count() > 0` gate; pillar 3 (strip bound shifts/perturbations before declaring)
    /// is a no-op today — primal phase 1 carries no shift — but becomes mandatory once #223 adds primal
    /// perturbation, so the strip belongs here (`2026-06-12-highs-primal-phase1-infeasibility-guard-trace`).
    fn phase1_handle_no_progress(&mut self) -> Option<Status> {
        // Pillars 1+2: if any eta updates have accumulated since the last from-scratch factor, the
        // data may be drifted. Reinvert, resync the basic values, and retry on exact data — no
        // conclusion is drawn on non-fresh factors.
        if self.basis_fact.eta_count() > 0 {
            self.refactorize_basis();
            if self.singular_basis {
                return Some(Status::IterationLimit); // singular refactorize (#210): exit safely
            }
            self.recompute_basic_values();
            return None; // continue: re-price / retry on the fresh basis
        }

        // Fresh factors. Recompute the basic values to be certain the infeasibility test reads exact
        // data (cheap — one FTRAN of the RHS), then confirm the model is still infeasible. If a fresh
        // resync cleared the violation, we are actually feasible: hand off to phase 2 (return `None`,
        // the loop top sees `primal_infeasibility() <= 0` and exits phase 1).
        self.recompute_basic_values();
        if self.primal_infeasibility() <= 0.0 {
            return None; // feasible after the fresh resync — not infeasible
        }
        // Fresh factors, exact values, no entering candidate, still infeasible: the phase-1 objective
        // is at its minimum with positive residual — the genuine infeasibility certificate.
        Some(Status::Infeasible)
    }

    /// The feasibility tolerance for a single bound violation, made **relative** to the magnitude of
    /// the value and the bound it is compared against: `feas · (1 + max(|v|, |lo|, |hi|))`.
    ///
    /// A purely *absolute* tolerance (`feas`) is too strict on ill-conditioned or badly-scaled LPs:
    /// the achievable residual on a basic variable of magnitude `M`, recovered through a basis of
    /// condition `κ`, is on the order of `κ · ε · M` — which can exceed `feas` even though the point
    /// is genuinely feasible (the [[scaling]] concept page; issue #33). On the #33 Vandermonde system
    /// the solver stalls at a violation of `1.3e-7` on a variable of magnitude `~40`: above the
    /// absolute `1e-7` bar, so the feasible vertex is falsely rejected as `Infeasible` — but only
    /// `~3e-9` *relative*, comfortably inside this bar (`1e-7 · 41 ≈ 4e-6`). Scaling (part 2) is the
    /// deeper fix; this relative bar is the cheap, immediate one, and the two compose
    /// ([[scaling#scaling-vs-relative-tolerances]]). For a well-scaled variable near magnitude 1 the
    /// bar is `≈ 2·feas`, so it does not loosen the common case meaningfully.
    fn bound_violation_tol(&self, v: f64, lo: f64, hi: f64) -> f64 {
        // Infinite bounds are never violated, so they must not inflate the scale (an `inf` bound
        // would make the bar `inf` and certify any violation against the *finite* bound). Only finite
        // magnitudes count.
        let finite = |x: f64| if x.is_finite() { x.abs() } else { 0.0 };
        let scale = finite(v).max(finite(lo)).max(finite(hi));
        self.opts.feasibility_tol * (1.0 + scale)
    }

    /// Sum of bound violations across the basic variables, each measured against a **relative**
    /// feasibility bar (see [`bound_violation_tol`](Self::bound_violation_tol)).
    fn primal_infeasibility(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..self.m {
            let b = self.basis[i];
            let v = self.x[b];
            let tol = self.bound_violation_tol(v, self.lo[b], self.hi[b]);
            if v > self.hi[b] + tol {
                s += v - self.hi[b];
            } else if v < self.lo[b] - tol {
                s += self.lo[b] - v;
            }
        }
        s
    }

    /// One phase-1 pivot, single-breakpoint ratio test. `dir = +1` means the entering variable
    /// increases, `−1` decreases. We move the entering variable until the *first* event:
    ///
    /// * a **feasible** basic variable reaches one of its finite bounds (and would leave), or
    /// * an **infeasible** basic variable returns to its violated bound (becoming feasible — also a
    ///   valid leaving event, capping the step so infeasibility never overshoots), or
    /// * the entering variable reaches its own opposite bound (a bound flip, no basis change).
    ///
    /// Taking the minimum positive breakpoint guarantees the total infeasibility does not increase.
    /// Returns false if the step is unbounded (should not occur — phase 1 is bounded below by 0).
    fn phase1_step(&mut self, q: usize, dir: f64, col: &[f64]) -> bool {
        let feas = self.opts.feasibility_tol;

        // The entering variable's own opposite-bound flip caps the step.
        let mut t_max = self.entering_bound_flip(q, dir);
        let mut leave: Option<(usize, f64, NonbasicAt)> = None;

        for (i, &ci) in col.iter().enumerate() {
            // d x_B[i] / dt = −dir * col[i].
            let delta = -dir * ci;
            if delta.abs() <= feas {
                continue;
            }
            let b = self.basis[i];
            let xb = self.x[b];

            // The bound this basic variable runs into, depending on its feasibility and direction.
            // The feasibility classification uses the same relative bar as `primal_infeasibility`, so
            // a variable counted infeasible here is exactly one the termination test still counts (a
            // variable inside its relative tolerance falls through to the feasible-leaving branches).
            let viol_tol = self.bound_violation_tol(xb, self.lo[b], self.hi[b]);
            let target: Option<(f64, NonbasicAt)> = if xb > self.hi[b] + viol_tol {
                // Above its upper bound. Moving down (delta < 0) it re-enters at hi.
                (delta < 0.0).then_some((self.hi[b], NonbasicAt::Upper))
            } else if xb < self.lo[b] - viol_tol {
                // Below its lower bound. Moving up (delta > 0) it re-enters at lo.
                (delta > 0.0).then_some((self.lo[b], NonbasicAt::Lower))
            } else if delta > 0.0 && self.hi[b].is_finite() {
                Some((self.hi[b], NonbasicAt::Upper))
            } else if delta < 0.0 && self.lo[b].is_finite() {
                Some((self.lo[b], NonbasicAt::Lower))
            } else {
                None
            };

            if let Some((bound, at)) = target {
                let t = ((bound - xb) / delta).max(0.0);
                if t < t_max {
                    t_max = t;
                    leave = Some((i, ci, at));
                }
            }
        }

        if !t_max.is_finite() {
            return false;
        }
        self.apply_step(q, dir, t_max, col, leave)
    }

    // --- Phase 2: optimize the real objective ----------------------------------------------

    fn phase2(&mut self) -> Status {
        // Start phase 2 from a fresh Devex reference frame: phase 1 priced a different (infeasibility)
        // objective without maintaining weights, so the current nonbasic set is the right frame for
        // the real objective. Cheap, and keeps the approximation honest.
        self.pricer.reset(self.ntot);
        // Discard any accumulated ratio-test tolerance drift entering phase 2 (no-op except EXPAND).
        self.ratio.reset();
        loop {
            if self.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize (#210)
            }
            if self.hit_resource_limit() {
                return Status::IterationLimit;
            }
            // `self.cost` is immutable for the solve; take it out so the `&mut self` pricing call
            // doesn't alias it, then restore. Zero-copy (a Vec move each way).
            let cost = std::mem::take(&mut self.cost);
            let y = self.btran(&cost);
            let entering = self.price(&cost, &y);
            self.cost = cost;

            let Some((q, dir)) = entering else {
                return Status::Optimal;
            };
            // FTRAN the entering column, then refactorize if it has drifted — a drifted `col` could
            // otherwise mislead the ratio test (even into a false unbounded) before the count cap.
            let col = self.ftran_col(q);
            let col = self.refactorize_if_drifted(q, col);
            if self.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize (#210)
            }
            match self.primal_ratio_test(q, dir, &col) {
                RatioOutcome::Unbounded => return Status::Unbounded,
                RatioOutcome::Step { t, leave } => {
                    // Capture the leaving variable + its row BEFORE apply_step mutates the basis, so
                    // the pricer's weight update sees the correct pivot. On a bound flip (leave is
                    // None) there is no basis change.
                    let leaving = leave.map(|(row, _, _)| (row, self.basis[row]));
                    if !self.apply_step(q, dir, t, &col, leave) {
                        return Status::Optimal; // degenerate stall handled by Bland inside price
                    }
                    if self.singular_basis {
                        // Mid-step singular refactorize inside `apply_step` (#210): same hole as
                        // the dual loop — `notify_pricer`'s pivot-row BTRAN would walk the dead
                        // factorization; exit before it exactly as the loop top would.
                        return Status::IterationLimit;
                    }
                    // Update the pricing rule's per-pivot state (no-op for Dantzig).
                    self.notify_pricer(q, leaving, &col);
                    // Advance the ratio rule's per-iteration state (no-op except EXPAND, whose
                    // working tolerance drifts one tick per accepted pivot).
                    self.ratio.on_step();
                }
            }
            self.iters += 1;
        }
    }

    // --- Dual phase 1 (#141): reach a dual-feasible basis ----------------------------------

    /// Dual **phase 1** (#141): make the current (cold-root) basis **dual-feasible** before the
    /// [`dual_phase2`](Self::dual_phase2) loop runs, by the **cost-shifting** approach
    /// (`dual-phase-1`, HiGHS / Koberstein — never big-M). Two cheap structural devices, no separate
    /// driver:
    ///
    /// 1. **Bound flips (free).** A nonbasic variable whose reduced cost is wrong-signed *and* has a
    ///    finite opposite bound is simply moved to that bound — the side where its reduced-cost sign is
    ///    valid. No pivot, no basis change; it just fixes dual feasibility for that column outright.
    /// 2. **Cost shift (the remainder).** A nonbasic variable still wrong-signed after (1) — i.e. it has
    ///    no finite opposite bound to flip to — gets its cost **temporarily shifted** by exactly its
    ///    reduced cost, so `d̄_j` becomes 0 (boundary-valid). After shifting every such offender the
    ///    basis is dual-feasible for the **shifted** costs, so [`dual_phase2`](Self::dual_phase2) can run.
    ///
    /// The shift is removed by the caller after phase 2 reaches the shifted optimum (a **primal-feasible**
    /// basis), which a short primal [`phase2`](Self::phase2) then re-optimizes under the true costs — the
    /// clean handoff (a primal-feasible basis is exactly the primal's start; only a few cleanup pivots).
    /// Returns the shift vector `c_shift` (length `ntot`, the amount added to each cost — zero except on
    /// shifted columns) so the caller can subtract it back out. A variable with a wrong-signed cost and
    /// **both** bounds infinite (a free variable that cannot be made dual-feasible) signals the original
    /// LP is **dual-infeasible** — caught downstream as the dual-unbounded / primal-unbounded case.
    ///
    /// At the all-logical start `y = 0`, so `d̄_j = c_j` for every nonbasic `j` — phase 1 reads costs
    /// directly. (After future warm starts the parent basis is already dual-feasible and phase 1 is a
    /// no-op, the B&B hot path — `dual-phase-1`.)
    fn dual_phase1(&mut self) -> Vec<f64> {
        let opt = self.opts.optimality_tol;
        let y = self.btran(&self.cost.clone());
        let mut shift = vec![0.0; self.ntot];

        // Indexes several parallel per-variable arrays (`status`, `cost`, `x`, `lo`/`hi`) plus
        // `shift` by `k` — the loop is over variables, not over one collection.
        #[allow(clippy::needless_range_loop)]
        for k in 0..self.ntot {
            let VarStatus::Nonbasic(at) = self.status[k] else {
                continue;
            };
            let d = self.reduced_cost(k, &self.cost, &y);
            match at {
                // At lower bound, dual feasibility wants `d̄ ≥ 0`. A negative reduced cost is wrong.
                NonbasicAt::Lower if d < -opt => {
                    if self.hi[k].is_finite() {
                        // Flip to the upper bound, where `d̄ ≤ 0` is the valid sign — free fix.
                        self.status[k] = VarStatus::Nonbasic(NonbasicAt::Upper);
                        self.x[k] = self.hi[k];
                    } else {
                        // No finite upper to flip to: shift the cost so `d̄_k` becomes 0.
                        shift[k] = -d;
                        self.cost[k] -= d;
                    }
                }
                // At upper bound, dual feasibility wants `d̄ ≤ 0`. A positive reduced cost is wrong.
                NonbasicAt::Upper if d > opt => {
                    if self.lo[k].is_finite() {
                        self.status[k] = VarStatus::Nonbasic(NonbasicAt::Lower);
                        self.x[k] = self.lo[k];
                    } else {
                        shift[k] = -d;
                        self.cost[k] -= d;
                    }
                }
                // A free nonbasic (parked at 0) wants `d̄ = 0`. Any nonzero reduced cost is a dual
                // infeasibility with no bound to flip to — shift it to 0 (a free var that cannot be
                // shifted feasibly surfaces as dual-unbounded in phase 2).
                NonbasicAt::Zero if d.abs() > opt => {
                    shift[k] = -d;
                    self.cost[k] -= d;
                }
                _ => {}
            }
        }

        // Bound flips moved some nonbasic values, so the basic variables must be recomputed to keep
        // `A x − I s = 0` before phase 2 reads them.
        self.recompute_basic_values();
        shift
    }

    // --- #223 anti-degeneracy cost perturbation -------------------------------------------------

    /// **#334 — effective dual perturbation decision.** The #223 cost perturbation is the dual's
    /// anti-degeneracy channel (HiGHS makes it the *primary* one — DSE weights do zero anti-cycling).
    /// It is **default-on whenever dual steepest-edge is selected** (`edge_weight == DualSteepestEdge`):
    /// DSE without perturbation cycles on degenerate instances (degen3: 58 s vs 1.7 s with it, the #329
    /// clamp-removal regression). Under the default Dantzig dual it stays **off** (perturbation is
    /// iter-neutral-to-negative there and does not help — degen3+Dantzig stalls regardless), unless
    /// explicitly enabled via [`Options::dual_perturb`]. So: on iff `dual_perturb || DSE`.
    fn effective_dual_perturb(&self) -> bool {
        self.opts.dual_perturb || self.opts.edge_weight == EdgeWeightMode::DualSteepestEdge
    }

    /// **Apply the #223 dual cost perturbation** (HiGHS `initialiseCost`), gated on **not near-optimal**.
    /// Perturbs each non-free/non-fixed variable's cost **toward the dual-feasible direction for its
    /// nonbasic bound** (lower→`+`, upper→`−`, boxed→`sign(c)`), so the perturbed problem stays
    /// dual-feasible while breaking the degenerate ties that stall the dual on ill-conditioned bases.
    /// The applied vector is stashed in [`perturb`](Self::perturb) for exact removal. No-op (and no
    /// allocation) when [`dual_perturb`](Options::dual_perturb) is off or the basis is near-optimal
    /// (nothing to break, nothing to pay to remove). Costs are the only thing touched; reduced costs are
    /// recomputed by the caller before phase 2 reads them.
    ///
    /// The gate (HEkkDual.cpp): near-optimal iff the basis is (nearly) primal-feasible — fewer than
    /// 1000 primal infeasibilities **and** the worst below `1e-3`. The magnitude follows the trace:
    /// `base = 5e-7 · max|c|` (damped by `√√` if `max|c| > 100`, capped at 1 when few vars are boxed),
    /// `xpert = (1 + rand) · (|c| + 1) · base` with a fixed-seed RNG (ADR 0003). Returns `true` if any
    /// perturbation was applied.
    fn dual_apply_perturbation(&mut self) -> bool {
        if !self.effective_dual_perturb() {
            return false;
        }
        // The near-optimal gate: count primal infeasibilities and the worst violation.
        let mut num_inf = 0usize;
        let mut max_inf = 0.0f64;
        for i in 0..self.m {
            let b = self.basis[i];
            let v = self.x[b];
            let tol = self.bound_violation_tol(v, self.lo[b], self.hi[b]);
            let viol = if v > self.hi[b] + tol {
                v - self.hi[b]
            } else if v < self.lo[b] - tol {
                self.lo[b] - v
            } else {
                0.0
            };
            if viol > 0.0 {
                num_inf += 1;
                max_inf = max_inf.max(viol);
            }
        }
        if num_inf < PERTURB_NEAR_OPTIMAL_COUNT && max_inf < PERTURB_NEAR_OPTIMAL_MAX {
            return false; // near-optimal: nothing to break, don't pay the removal cost
        }

        // Magnitude base (HEkk.cpp:2437). `boxed_rate` = fraction of variables with a finite box.
        let max_abs_cost = self.cost.iter().fold(0.0f64, |m, &c| m.max(c.abs()));
        let mut base_cost = max_abs_cost;
        if base_cost > 100.0 {
            base_cost = base_cost.sqrt().sqrt(); // damp huge costs
        }
        let boxed = (0..self.ntot)
            .filter(|&k| self.lo[k].is_finite() && self.hi[k].is_finite())
            .count();
        let boxed_rate = boxed as f64 / self.ntot.max(1) as f64;
        if boxed_rate < 0.01 {
            base_cost = base_cost.min(1.0); // few boxed → cap at 1
        }
        let base = PERTURB_MULTIPLIER * PERTURB_SCALE * base_cost;
        if base == 0.0 {
            return false; // zero-cost problem: nothing to perturb
        }

        // A fixed-seed xorshift64 RNG (ADR 0003 reproducibility — no `rand` dependency).
        let mut rng_state: u64 = PERTURB_SEED;
        let mut next_rand = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            // Map to [0, 1): take the top 53 bits as an f64 mantissa.
            (rng_state >> 11) as f64 / (1u64 << 53) as f64
        };

        self.perturb.clear();
        self.perturb.resize(self.ntot, 0.0);
        let mut applied = false;
        #[allow(clippy::needless_range_loop)]
        // indexes cost/lo/hi/status/perturb together, by variable
        for k in 0..self.ntot {
            // Sign toward the dual-feasible direction for the side the variable **currently sits at**
            // (phase 1 has already placed every nonbasic). Lower wants `d̄ ≥ 0` → `+`; Upper wants
            // `d̄ ≤ 0` → `−`; a free `Zero` nonbasic and basic variables get none (a basic var's `d̄` is
            // 0 by definition; perturbing its cost would only inject a spurious reduced cost). Keying off
            // the *placement* — not the bound type / `sign(c)` — is the correctness crux: it guarantees
            // the perturbation pushes `d̄` further into the feasible sign, never across zero, so the
            // perturbed basis stays dual-feasible.
            let sign = match self.status[k] {
                VarStatus::Nonbasic(NonbasicAt::Lower) => 1.0,
                VarStatus::Nonbasic(NonbasicAt::Upper) => -1.0,
                VarStatus::Nonbasic(NonbasicAt::Zero) | VarStatus::Basic => 0.0,
            };
            if sign == 0.0 {
                continue;
            }
            let xpert = (1.0 + next_rand()) * (self.cost[k].abs() + 1.0) * base;
            let p = sign * xpert;
            self.perturb[k] = p;
            self.cost[k] += p;
            applied = true;
        }
        if !applied {
            self.perturb.clear(); // nothing applied (all basic / free-Zero): free the buffer
        }
        applied
    }

    /// **Strip the #223 perturbation** (`cost −= perturb`) and clear it, so subsequent work is at the
    /// **true** costs. Idempotent / no-op when no perturbation is live. The caller must recompute the
    /// reduced costs after this (the maintained `dual_d` is now stale) and re-optimize from the
    /// primal-feasible basis — declaring any status on a still-perturbed basis is a false status
    /// (`#241`/`#267` strip-before-declare).
    fn dual_strip_perturbation(&mut self) {
        if self.perturb.is_empty() {
            return;
        }
        for (c, p) in self.cost.iter_mut().zip(&self.perturb) {
            *c -= *p;
        }
        self.perturb.clear();
    }

    /// **Bound-flipping dual phase 1** (#267 — the structural fix). Reaches dual feasibility at the
    /// **true** costs by running the dual simplex itself on a **synthetic-bound subproblem**, instead
    /// of the [`dual_phase1`](Self::dual_phase1) cost-shift that strands the basis and pays a primal
    /// cleanup ([[2026-06-12-dual-handoff-cleanup-rootcause|#267 root cause]]).
    ///
    /// Opt-in behind [`DualPhase1::BoundFlip`] (default [`DualPhase1::CostShift`]). Correct on the full
    /// broad-9; eliminates greenbea's ~44 % primal cleanup (5.82 s → 3.24 s,
    /// [[2026-06-12-bound-flip-phase1-greenbea-win]]). The bound swap **alone** does nothing — at the raw
    /// synthetic start `x_B = 0` lies inside every synthetic box, so the primal-infeasibility CHUZR finds
    /// no leaving row (afiro → 0, [[2026-06-12-dual-handoff-cleanup-rootcause|banked dead-end]]); the
    /// load-bearing step is the `correctDualInfeasibilities` flip (see
    /// [`bound_flip_correct_dual_infeasibilities`](Self::bound_flip_correct_dual_infeasibilities)) that
    /// injects each nonbasic dual infeasibility into `x_B`.
    ///
    /// Construction (costs are **never** touched — they stay the true LP costs throughout). Replace the
    /// box of **every** variable (structural *and* logical) by a synthetic one chosen **by its true
    /// bound type** ([[2026-06-12-highs-bound-flip-phase1-trace|HiGHS `initialiseBound`]], the side by
    /// **type, not cost sign**):
    ///
    /// | true bound type        | synthetic box   | nonbasic side |
    /// |------------------------|-----------------|---------------|
    /// | free `(−∞, +∞)`        | `[−1000, 1000]` | Zero (0)      |
    /// | upper-only `(−∞, u]`   | `[−1, 0]`       | Upper (0)     |
    /// | lower-only `[l, +∞)`   | `[0, 1]`        | Lower (0)     |
    /// | boxed / fixed          | `[0, 0]`        | (fixed, 0)    |
    ///
    /// Every nonbasic sits at value **0**. The all-logical start is deliberately dual-infeasible. The
    /// loop run below (the phase-2 spine on the synthetic problem) is the **placeholder** that the
    /// phase-1 CHUZR will replace; when the sum of dual infeasibilities reaches zero the basis is
    /// dual-feasible **at the true costs**, and a genuine residual (a free direction that cannot be
    /// zeroed) surfaces as the true primal being unbounded.
    ///
    /// Handoff: restore the true bounds, then re-seat every nonbasic at the **dual-feasible** true
    /// bound — the bound where its true-cost reduced cost `d̄_k` is valid-signed (HiGHS
    /// `initialiseNonbasicValueAndMove` at the 1→2 transition). Phase 1 fixes **boxed** variables at the
    /// synthetic `[0,0]`, so it never decides their dual side; on restore each nonbasic (boxed ones
    /// included) is placed at the bound that keeps the basis dual-feasible at the true costs — a free
    /// bound flip, *not* a cost shift. Recompute `x_B` and run the true-problem phase 2, which drives
    /// out the (genuine, small) primal infeasibility the bound-value restore introduced. **No cost
    /// shift to remove, no handoff distance** — the ~44% greenbea primal cleanup is gone structurally.
    /// Returns the **true-problem** status.
    fn dual_phase1_bound_flip(&mut self) -> Status {
        // Save the true boxes for every variable (structurals + logicals) for the phase-1→2 restore.
        let true_lo = self.lo.clone();
        let true_hi = self.hi.clone();

        // Synthetic bounds by true bound type, on EVERY variable (the HiGHS `initialiseBound` table).
        // Nonbasics are re-seated at the synthetic side (value 0); basic variables only get the box.
        for k in 0..self.ntot {
            let lo_fin = true_lo[k].is_finite();
            let hi_fin = true_hi[k].is_finite();
            let (slo, shi, at) = match (lo_fin, hi_fin) {
                (false, false) => (-1000.0, 1000.0, NonbasicAt::Zero), // free surrogate
                (false, true) => (-1.0, 0.0, NonbasicAt::Upper),       // upper-only: d̄ ≤ 0
                (true, false) => (0.0, 1.0, NonbasicAt::Lower),        // lower-only: d̄ ≥ 0
                (true, true) => (0.0, 0.0, NonbasicAt::Lower), // boxed/fixed: no contribution
            };
            self.lo[k] = slo;
            self.hi[k] = shi;
            if let VarStatus::Nonbasic(_) = self.status[k] {
                self.status[k] = VarStatus::Nonbasic(at);
                self.x[k] = 0.0; // every synthetic seat is at value 0
            }
        }

        // Phase 1 driven by the **`correctDualInfeasibilities` flip** (#13 trace — the load-bearing
        // step), wrapped in a **correct-and-resolve loop** that mirrors HiGHS running
        // `correctDualInfeasibilities` at every rebuild. With every nonbasic seated at synthetic value
        // 0, `x_B = 0` lies inside every synthetic basic box, so the primal-infeasibility CHUZR finds
        // nothing and phase 1 does zero work. The flip bridges dual→primal infeasibility: for each
        // nonbasic whose true-cost reduced cost `d̄` is wrong-signed for its synthetic side (a dual
        // infeasibility), flip it to the opposite synthetic bound — a **nonzero** value — so the
        // resulting `x_B` carries that dual infeasibility as a synthetic primal infeasibility CHUZR can
        // drive out. The dual loop then drives it out; but reaching synthetic-primal-feasibility once is
        // NOT enough — a mid-loop refactorize recomputes the reduced costs and can surface *new*
        // dual infeasibilities the single entry flip never saw. So: flip, solve the synthetic problem,
        // and **re-flip any residual dual infeasibilities, re-solving, until none remain** — exactly the
        // phase-1 exit `no leaving row && dual_obj == 0`. Costs are never touched (every nonbasic is
        // synthetic-boxed, so the correction is always a bound flip, never a cost shift).
        // Safety cap on correct-and-resolve rounds: each round either drives the dual-infeasibility
        // count down (progress) or, pathologically, oscillates — bound it so a degenerate instance can
        // never spin. `ntot` rounds is far more than the count can require (each round removes ≥1 and
        // re-introduces fewer); past it, fall through to the terminal handling.
        let max_rounds = self.ntot.max(1);
        let mut synth_status = Status::Optimal;
        for _ in 0..max_rounds {
            let flipped = self.bound_flip_correct_dual_infeasibilities();
            if flipped > 0 {
                // The flips moved nonbasic values; recompute `x_B` so CHUZR sees the new infeasibility.
                self.recompute_basic_values();
            }
            let snap = self.phase_snap();
            synth_status = self.dual_phase2();
            self.phases.dual_loop = self.phase_delta(snap);
            if self.singular_basis || synth_status != Status::Optimal {
                break; // singular / iteration-limit: terminal, handled below
            }
            // Synthetic-optimal: if no nonbasic is still dual-infeasible at the true costs, the basis is
            // dual-feasible at the true costs — phase 1 is done. Otherwise correct the residuals and
            // re-solve on the next round.
            if self.bound_flip_count_dual_infeasibilities() == 0 {
                break;
            }
        }
        // Restore the true bounds before interpreting the synthetic outcome.
        self.lo = true_lo;
        self.hi = true_hi;
        // #16 robustness fallback. Bound-flip phase 1 can FAIL TO ESTABLISH A CLEAN DUAL-FEASIBLE
        // HANDOFF on degenerate small/boxed instances: the synthetic-box table collapses a *boxed*
        // variable (both true bounds finite) to a degenerate `[0,0]` point box (`(true,true) =>
        // (0.0,0.0,Lower)` above), and on e.g. a 2×1 boxed-var + single-range-row reduced LP the
        // synthetic dual stalls before any pivot — the synthetic solve returns `IterationLimit`
        // (sometimes via a mid-solve singular refactorize, `singular_basis`; sometimes a zero-progress
        // no-handoff exit). Neither is a property of the instance: the robust cost-shifting phase 1
        // (#141) solves the *same* LP in one pivot. So do NOT surface a false `IterationLimit` —
        // signal the dispatch ([`run`](Self::run)) to retry this solve via cost-shifting phase 1. A
        // pure robustness fallback: it fires only when bound-flip cannot reach a handoff, never on
        // instances where it does (the entire broad-9), so the bound-flip carry is unchanged there.
        if self.singular_basis || synth_status == Status::IterationLimit {
            self.singular_basis = false; // consumed — the fallback refactorizes the cold basis afresh
            self.bound_flip_phase1_fell_back = true;
            return Status::IterationLimit; // sentinel; the dispatch checks the flag, not this status
        }
        match synth_status {
            // Clean dual-feasible handoff → run the true-problem phase 2 below.
            Status::Optimal => {}
            // A synthetic `Infeasible` means the dual-infeasibility sum cannot be driven to zero: a
            // residual dual infeasibility at the true costs ⇒ the true primal is **unbounded**. (The
            // synthetic LP is itself always primal-feasible — `[0,0]`/`[±1,0]`/`[-1000,1000]` boxes
            // around the logical basis — so an `Infeasible` verdict is the dual-side unboundedness
            // signal, not a true primal infeasibility.)
            Status::Infeasible => return Status::Unbounded,
            // Anything else (Optimal/Infeasible/IterationLimit are exhaustive for the synthetic solve):
            // terminal, surface as-is.
            other => return other,
        }

        // Re-seat every nonbasic at the dual-feasible true bound, then recompute `x_B`. The reduced
        // costs are taken against the post-phase-1 basis (`y = c_B B⁻¹`); since `y` does not depend on
        // nonbasic placement, one BTRAN before the loop is exact for every `k`.
        let opt = self.opts.optimality_tol;
        let y = self.btran(&self.cost.clone());
        for k in 0..self.ntot {
            if let VarStatus::Nonbasic(_) = self.status[k] {
                let d = self.reduced_cost(k, &self.cost, &y);
                // Dual feasibility wants `d̄ ≥ 0` at Lower, `d̄ ≤ 0` at Upper, `d̄ = 0` at a free Zero.
                // Pick the side whose sign `d̄` satisfies; if only one bound is finite, that side; if
                // both (boxed), the side matching the sign of `d̄`; if neither (free), Zero.
                let lo_fin = self.lo[k].is_finite();
                let hi_fin = self.hi[k].is_finite();
                let at = match (lo_fin, hi_fin) {
                    (true, true) => {
                        // Boxed: place where d̄ is valid-signed (d̄ ≥ 0 → Lower, else Upper).
                        if d >= -opt {
                            NonbasicAt::Lower
                        } else {
                            NonbasicAt::Upper
                        }
                    }
                    (true, false) => NonbasicAt::Lower, // lower-only: d̄ should be ≥ 0
                    (false, true) => NonbasicAt::Upper, // upper-only: d̄ should be ≤ 0
                    (false, false) => NonbasicAt::Zero, // free: d̄ should be ≈ 0
                };
                self.status[k] = VarStatus::Nonbasic(at);
                self.x[k] = self.nonbasic_value(k, at);
            }
        }
        self.recompute_basic_values();
        let snap = self.phase_snap();
        let status = self.dual_phase2();
        self.phases.primal2 = self.phase_delta(snap);
        if status != Status::Optimal {
            return status;
        }
        // The true-bounds dual phase 2 hands back a **primal-feasible** basis. In exact arithmetic that
        // is optimal (dual feasibility was maintained); but on the hard tier the bound restore can leave
        // a large primal infeasibility that the dual drives out over a long eta chain, and the
        // maintained reduced costs (#50) drift enough that phase 2 stops at primal feasibility on a basis
        // carrying a few residual **dual** infeasibilities (the #186 drift family — a *primal*-feasible
        // but not-quite-dual-feasible vertex, slightly suboptimal). The dual loop cannot repair these (it
        // only pivots on primal-infeasible rows, and there are none). A short **primal** phase-2 cleanup
        // does exactly the right thing: it drives out the residual dual infeasibilities while preserving
        // primal feasibility, landing the true optimum. With a dual-feasible handoff this is a no-op; the
        // cleanup is bounded by the (small, drift-sized) number of residual violations — *not* the
        // cost-shift path's 1147-violation cascade.
        self.refactorize_basis();
        if self.singular_basis {
            return Status::IterationLimit;
        }
        self.recompute_basic_values();
        if self.bound_flip_count_dual_infeasibilities() == 0 {
            return Status::Optimal; // genuinely optimal: primal- and dual-feasible at the true costs
        }
        let snap = self.phase_snap();
        let status = self.phase2();
        self.phases.primal2 = self.phase_delta(snap);
        status
    }

    /// **The `correctDualInfeasibilities` flip** (#267 bound-flip phase 1, #13 trace). For each nonbasic
    /// variable whose reduced cost `d̄_k = c_k − yᵀa_k` is **dual-infeasible** for the synthetic side it
    /// sits at, flip it to the **opposite synthetic bound**. The flip turns each dual infeasibility (on
    /// the nonbasic reduced cost) into a **nonzero** nonbasic value, so the resulting `x_B` carries the
    /// synthetic primal infeasibility the shared CHUZR drives out. Run before each phase-1 CHUZR
    /// (entry + after a rebuild). Costs are untouched: under the synthetic bounds every nonbasic is
    /// boxed, so the correction is always a bound flip (never a cost shift). Returns the number flipped.
    fn bound_flip_correct_dual_infeasibilities(&mut self) -> usize {
        let opt = self.opts.optimality_tol;
        let y = self.btran(&self.cost.clone());
        let mut flipped = 0;
        for k in 0..self.ntot {
            let VarStatus::Nonbasic(at) = self.status[k] else {
                continue;
            };
            let d = self.reduced_cost(k, &self.cost, &y);
            // Dual feasibility wants `d̄ ≥ 0` at Lower, `d̄ ≤ 0` at Upper, `d̄ = 0` at a free Zero. A
            // wrong-signed `d̄` is a dual infeasibility; flip to the opposite synthetic bound to make it
            // a (nonzero-valued) primal infeasibility the dual loop then removes.
            let flip = match at {
                NonbasicAt::Lower if d < -opt => Some(NonbasicAt::Upper),
                NonbasicAt::Upper if d > opt => Some(NonbasicAt::Lower),
                // A free nonbasic (synthetic `[−1000, 1000]` at Zero) with nonzero `d̄` is dual-infeasible
                // with no single opposite bound; send it to the synthetic bound whose side `d̄` violates
                // toward (HiGHS seats free vars to the surrogate bound the dual step drives against).
                NonbasicAt::Zero if d > opt => Some(NonbasicAt::Lower),
                NonbasicAt::Zero if d < -opt => Some(NonbasicAt::Upper),
                _ => None,
            };
            if let Some(new_at) = flip {
                self.status[k] = VarStatus::Nonbasic(new_at);
                self.x[k] = self.nonbasic_value(k, new_at);
                flipped += 1;
            }
        }
        flipped
    }

    /// Count nonbasics dual-infeasible at the **true** costs (the bound-flip phase-1 exit test). Zero ⇒
    /// the basis is dual-feasible at the true costs and phase 1 is done. Same predicate as the flip,
    /// without mutating — used to decide whether another correct-and-resolve round is needed.
    fn bound_flip_count_dual_infeasibilities(&self) -> usize {
        let opt = self.opts.optimality_tol;
        let y = self.btran(&self.cost.clone());
        let mut n = 0;
        for k in 0..self.ntot {
            let VarStatus::Nonbasic(at) = self.status[k] else {
                continue;
            };
            let d = self.reduced_cost(k, &self.cost, &y);
            let bad = match at {
                NonbasicAt::Lower => d < -opt,
                NonbasicAt::Upper => d > opt,
                NonbasicAt::Zero => d.abs() > opt,
            };
            if bad {
                n += 1;
            }
        }
        n
    }

    // --- Dual phase 2 (the #131 spine) -----------------------------------------------------

    /// The **dual simplex** phase-2 loop (#131 spine). Assumes a **dual-feasible** start (all reduced
    /// costs valid-signed; for a cold root that is dual phase 1's cost-shifted basis or the gate's
    /// dual-feasible fixtures, and on a B&B node the warm-started parent basis). Keeps dual feasibility
    /// and drives out **primal** infeasibility — the mirror of [`phase2`](Self::phase2). One iteration
    /// (`dual-driver-design`):
    ///
    /// 1. **Price (choose leaving row `p`)** — a primal-infeasible basic variable, Dantzig =
    ///    most-infeasible (DSE is a later sub-issue).
    /// 2. **Pivotal row** — `α_pj = (B⁻¹ a_j)_p = ρᵀ a_j` via [`compute_pivot_row`](Self::compute_pivot_row)
    ///    (BTRAN of `e_p`, then the hyper-sparse projection — reused verbatim from Devex).
    /// 3. **Dual ratio test (choose entering `q`)** — the nonbasic `j` of the right sign that bounds the
    ///    dual step `|d̄_j / α_pj|` (exact, largest-pivot tiebreak; bound-flipping/BFRT is a later
    ///    sub-issue).
    /// 4. **FTRAN** the entering column and **pivot** — `apply_step` (FT update + basis swap), then
    ///    update the reduced costs from the dual step.
    ///
    /// Termination: no primal-infeasible basic var → **optimal**; the dual ratio test finds no bounding
    /// entering var → *possibly* primal infeasible, gated through the **#14 safeguard**
    /// ([`dual_handle_no_entering`](Self::dual_handle_no_entering)) — never declared from the inner
    /// pivot signal alone, only after a fresh refactorize and a **verified** Farkas ray
    /// (`dual-infeasibility-declaration`); an unverified ray taboos the row and the solve continues.
    fn dual_phase2(&mut self) -> Status {
        // #343 visited-basis taboo: seed the basis-set hash from the starting basis and clear any
        // stale visited set / cycle telemetry from a prior driver phase. From here the hash is
        // maintained incrementally per pivot and re-derived on every refactorize.
        self.rehash_basis();
        self.dual_visited_bases.clear();
        self.dual_visited_bases.insert(self.dual_basis_hash);
        self.dual_last_cycle_iter = None;
        loop {
            if self.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize (#210)
            }
            if self.hit_resource_limit() {
                return Status::IterationLimit;
            }

            // #50: ensure the maintained reduced costs are valid — recomputed fresh after any
            // from-scratch refactorize (one dense cost-BTRAN per refactorize instead of per
            // iteration; between refactorizes the per-pivot update below keeps them current).
            if !self.dual_d_valid {
                self.recompute_dual_reduced_costs();
            }

            // #513 positive-edge: rebuild the per-row compatibility partition on the cadence (one FTRAN
            // of the dual-degenerate-column aggregate per refresh, ~every POSITIVE_EDGE_CADENCE pivots —
            // NOT per pivot, so it amortizes). `positive_edge_next_refresh` is set to `iters` on a
            // from-scratch refactorize (jump-detection), forcing an immediate rebuild here. No-op +
            // unallocated unless armed. Requires valid reduced costs — guaranteed by the recompute above.
            if !self.positive_edge_compatible.is_empty()
                && self.iters >= self.positive_edge_next_refresh
            {
                self.positive_edge_refresh();
                self.positive_edge_next_refresh = self.iters + POSITIVE_EDGE_CADENCE;
            }

            // 1. Choose the leaving row, with the DSE **write-back-on-select** drift control (HiGHS's
            //    entire DSE drift control — no weight recompute anywhere). Pick the candidate by the
            //    cheap weight, BTRAN its `e_p` to get the exact `ρᵀρ = ‖B⁻ᵀe_p‖²` (free — it is the
            //    pivot-row BTRAN), and if the cheap weight had rotted *too small* (so the row looked
            //    over-attractive), write back the exact weight and re-choose. A collapsed non-pivotal
            //    weight thus self-corrects exactly when it would wrongly win selection. Under Dantzig the
            //    validate loop is a single pass (no DSE state). On accept, `ρ` is live in `rho_buf`.
            //    Taboo rows (#14) are skipped inside `dual_choose_leaving`.
            let Some((p, leave_at, infeas)) = self.dual_choose_leaving_validated() else {
                // No leaving candidate. On exact (fresh) data with no taboo masking, that means primal
                // feasible ⇒ optimal (HiGHS's `row_out == kNoRowChosen ⇒ cleanup ⇒ OPTIMAL`). But if a
                // taboo masked the only infeasible row(s), or the data may be drifted, we must NOT
                // conclude Optimal on a still-infeasible point (#14). Resolve against exact data.
                match self.dual_recheck_feasibility() {
                    Some(status) => return status,
                    None => continue, // refactorized + un-tabooed on stale data; re-pick on fresh data
                }
            };

            // 2. Pivotal row α_pj = (B⁻¹ a_j)_p over all nonbasic j — projected from the `ρ` the
            //    accepting BTRAN already left in `rho_buf` (no repeat BTRAN).
            let mut alpha = std::mem::take(&mut self.alpha_buf);
            self.project_pivot_row(&mut alpha);

            // DSE: form the DSE column `τ = B⁻¹ρ` (one extra FTRAN — DSE's whole marginal cost over
            // Dantzig) from the live `ρ`, before the entering-column FTRAN guard can refactorize.
            #[cfg(feature = "ftran-profile")]
            let tau_t0 = std::time::Instant::now();
            self.dse_form_tau();
            #[cfg(feature = "ftran-profile")]
            {
                self.tau_ftran_nanos += tau_t0.elapsed().as_nanos() as u64;
            }

            // 3. Dual ratio test: the entering q that bounds the dual step. The reduced costs d̄_j
            // it reads are the **maintained** vector (#50) — no per-iteration cost-BTRAN.
            //
            // #140 BFRT: when enabled, take the **long step** — `dual_ratio_test_bfrt` returns the
            // entering `q` plus a set of **boxed** nonbasics to flip past. Apply the flips (one
            // aggregated FTRAN folds them into `x_B`), then compute the pivot's `(dir, t)` from the
            // **residual** leaving-row motion (the flips have already absorbed part of `infeas`). With
            // BFRT off, or when the flip set is empty (no boxed breakpoints — `degen3`/`25fv47`), this is
            // bit-identical to the standard smallest-ratio test.
            let entering = if self.opts.bound_flip_ratio {
                self.dual_ratio_test_bfrt(leave_at, infeas, &alpha, &self.dual_d)
            } else {
                None
            };
            self.alpha_buf = alpha;

            let (q, dir, t) = if let Some((q, flips)) = entering {
                // Apply the boxed flips first (a guard-fallback to a single pivot if a flip target is
                // non-finite — should never fire). Then the residual the pivot must still drive out is
                // `bound_p − x[basis[p]]` against the updated `x_B`.
                let pivot_only = !self.apply_bound_flips(&flips);
                if !flips.is_empty() && !pivot_only {
                    self.bound_flips += flips.len() as u64;
                    self.bound_flip_steps += 1;
                }
                let bound_p = self.nonbasic_value(self.basis[p], leave_at);
                let residual = bound_p - self.x[self.basis[p]];
                // x_B[p] changes by −dir·α_pq·t under a step `t·dir`; solve −dir·α_pq·t = residual.
                let signed = residual / -self.alpha_buf[q];
                let dir = if signed >= 0.0 { 1.0 } else { -1.0 };
                (q, dir, signed.abs())
            } else if self.opts.bound_flip_ratio {
                // BFRT enabled but no eligible entering — the dual no-entering signal (#14).
                match self.dual_handle_no_entering(p, leave_at) {
                    Some(status) => return status,
                    None => continue,
                }
            } else {
                // Standard smallest-ratio test (BFRT off) — reads the pivot row back from `alpha_buf`
                // (all immutable borrows of `self`; no clone, so the default path is unchanged).
                let Some((q, dir, t)) =
                    self.dual_ratio_test(leave_at, infeas, &self.alpha_buf, &self.dual_d)
                else {
                    match self.dual_handle_no_entering(p, leave_at) {
                        Some(status) => return status,
                        None => continue,
                    }
                };
                (q, dir, t)
            };

            // 3b. #343 visited-basis cycling detection — the deterministic anti-cycling backstop that
            // #223 perturbation and #29 EXPAND (which only *prevent / resist* cycling) lack. The pivot
            // `(leaving = basis[p], entering = q)` would move the basis *set* to a known hash; XOR the
            // leaving column out and the entering column in (a real basis change — this phase-2 spine
            // takes no bound flips, so every committed step is exactly this swap). If that prospective
            // basis was already visited *and* the previous revisit was on the immediately preceding
            // iteration, we are in a live cycle (HiGHS's `previous_iteration_cycling_detected + 1`
            // discriminator — a lone revisit can be a benign degenerate touch and is tolerated). Break
            // it deterministically: taboo the leaving row so CHUZR must pick a different one, and force a
            // fresh refactorize so the next pass prices on exact factors. The taboo is set *after* the
            // refactorize (which clears the #14 mask) so it survives, and is a one-iteration mask cleared
            // on the next commit below.
            if !self.dual_cycle_taboo.is_empty() {
                let prospective =
                    self.dual_basis_hash ^ column_hash(self.basis[p]) ^ column_hash(q);
                if self.dual_visited_bases.contains(&prospective) {
                    let consecutive = self.dual_last_cycle_iter == Some(self.iters.wrapping_sub(1));
                    self.dual_last_cycle_iter = Some(self.iters);
                    // Only taboo when there is **another** infeasible row to fall back to. Tabooing the
                    // *sole* infeasible row would mask it from the next CHUZR, which would then find no
                    // candidate and (after a fresh recheck) stop with a **false** IterationLimit — the
                    // taboo must never manufacture a termination the un-tabooed solve wouldn't reach. A
                    // confirmed cycle whose only escape row is the one we are leaving cannot be broken
                    // by row-masking anyway; fall through and let the pivot commit (the iteration cap /
                    // Bland are the backstop there). HiGHS's `applyTabooRowOut` zeros one row's
                    // infeasibility but its CHUZR still has the rest of the infeasible set to choose
                    // from; this guards the degenerate case where it does not.
                    if consecutive && self.has_alternative_infeasible_row(p) {
                        // Live cycle: refactorize (clears #14 taboos, re-derives the hash, wipes the
                        // visited set), then taboo row `p` so the very next CHUZR cannot re-take the
                        // cycling pivot. No iteration is consumed — re-pick on the fresh, masked basis.
                        self.refactorize_basis();
                        if self.singular_basis {
                            return Status::IterationLimit; // singular refactorize (#210)
                        }
                        self.recompute_basic_values();
                        self.dual_cycle_taboo[p] = true;
                        self.dual_cycle_breaks += 1;
                        continue;
                    }
                    // A lone (non-consecutive) revisit, or a confirmed cycle with no fallback row —
                    // recorded above, tolerated. Fall through and commit the pivot as normal.
                }
            }

            // 4. FTRAN the entering column, guard against eta drift, then pivot. `col[p]` is the
            // pivot α_pq; the leaving basic snaps exactly onto `leave_at` in `apply_step`. Snapshot the
            // refactorize count first: if the FTRAN guard (or the post-pivot eta-budget rebuild) rebuilds
            // the basis, `τ`/ρ become images under the *old* B and must not feed the cheap DSE update.
            let refac_before = self.refactorizes;
            let col = self.ftran_col(q);
            let col = self.refactorize_if_drifted(q, col);
            if self.singular_basis {
                return Status::IterationLimit; // mid-solve singular refactorize (#210)
            }
            let leaving_var = self.basis[p];
            if !self.apply_step(q, dir, t, &col, Some((p, col[p], leave_at))) {
                return Status::Optimal;
            }
            if self.singular_basis {
                // Mid-step singular refactorize inside `apply_step` (#210): the factorization is a
                // partially-built carcass, so any post-pivot work touching it would walk garbage
                // structure. Exit here exactly as the loop top would — the loop-top guard alone is
                // too late for this path.
                return Status::IterationLimit;
            }
            // #50: fold the pivot into the maintained reduced costs from the pivotal row still in
            // `alpha_buf`. Skipped if a mid-step refactorize (drift guard / eta budget) already
            // invalidated them — the loop top recomputes.
            if self.dual_d_valid {
                self.dual_update_reduced_costs(q, leaving_var);
            }
            // No pricer notify (#202): the dual loop never reads the primal pricer
            // (`dual_choose_leaving` is Dantzig-by-infeasibility, the ratio test consults nothing,
            // and DSE (#139) lives on `EdgeWeightMode` with its own recurrence below — not the
            // `Pricing` trait), and the only later consumer — the phase-1-shift cleanup
            // [`phase2`](Self::phase2) — resets the Devex reference frame on entry, discarding any
            // weights maintained here. The notify cost one extra BTRAN + pivot-row projection per
            // dual pivot (~14.6 % of the dual greenbea wall,
            // `2026-06-11-greenbea-profile-post-ft`) feeding state with no reader. NOT bit-for-bit:
            // the removed BTRAN also fed the #164 result-density EWMA, so the sparse/dense kernel
            // gate can flip at different pivots and hyper-sparse instances may take a slightly
            // different — equally valid — pivot path; dense-ρ instances are bit-identical.
            // 5. DSE weight update (the rank-1 Forrest–Goldfarb sweep). The leaving weight `w[p]` was
            // already CHUZR-validated against the exact `ρᵀρ` at selection, so the recurrence consumes
            // it directly. If a refactorize fired between forming `τ` and here, the sweep is skipped
            // (`τ` may be from a drifted factor) — only `w[p]` is set. No-op under Dantzig.
            if !self.dse_weight.is_empty() {
                let refactorized = self.refactorizes != refac_before;
                self.dse_update(p, &col, refactorized);
                // #22 weight-rot guard. The refactorize layer (3) is handled in `refactorize_basis`; here
                // we apply the per-pivot layers: the explicit fixed-interval probe
                // (`dual_dse_recompute_interval`, the measurement seam) and/or the smart trigger
                // (`dual_dse_smart_refresh` — divergence-ratio>9 OR the periodic floor). A recompute
                // discards the Forrest–Goldfarb round-off before it forces the CHUZR re-choose storm.
                let it = self.iters + 1;
                let interval_due = self
                    .opts
                    .dual_dse_recompute_interval
                    .is_some_and(|n| n > 0 && it.is_multiple_of(n));
                let smart_due = self.opts.dual_dse_smart_refresh
                    && (self.dse_max_divergence > DSE_DIVERGENCE_RATIO_MAX
                        || it.saturating_sub(self.last_dse_recompute_iter)
                            >= self.dse_recompute_period());
                if (interval_due || smart_due) && !refactorized {
                    // Skip if a refactorize already fired this pivot — `refactorize_basis` (layer 3)
                    // refreshed the weights exactly, so an immediate second recompute is wasted work.
                    self.recompute_dse_weights();
                    self.dse_recomputes += 1;
                    self.last_dse_recompute_iter = it;
                }
            }
            // A pivot changed the basis and added an eta: the factors are no longer fresh, and any
            // taboo earned on the prior basis no longer applies (#14). Both are reset here, the single
            // post-pivot point, so the no-entering branch always sees an accurate `dual_fresh_factors`.
            self.dual_fresh_factors = false;
            self.dual_taboo_rows.iter_mut().for_each(|t| *t = false);
            // #343: maintain the basis-set hash and record the landed basis as visited. If a from-scratch
            // refactorize fired anywhere in the pivot (drift guard or eta budget), `refactorize_basis`
            // already re-derived the hash from the new `self.basis` — skip the incremental update;
            // otherwise XOR the leaving column out and the entering column in (the swap `apply_step`
            // just made). Then insert the new hash into the visited set and clear the one-iteration
            // cycle-taboo mask (HiGHS's `clearBadBasisChangeTabooFlag` after the basis change commits).
            if !self.dual_cycle_taboo.is_empty() {
                let refactorized = self.refactorizes != refac_before;
                if !refactorized {
                    self.dual_basis_hash ^= column_hash(leaving_var) ^ column_hash(q);
                }
                self.dual_visited_bases.insert(self.dual_basis_hash);
                self.dual_cycle_taboo.iter_mut().for_each(|t| *t = false);
            }
            self.iters += 1;
        }
    }

    /// **#14 safeguard — the dual no-entering branch.** The dual ratio test found no eligible entering
    /// variable for leaving row `p`: the dual step is *suspected* unbounded, so the primal is
    /// *possibly* infeasible. HiGHS never declares from this signal alone; neither do we
    /// (`dual-infeasibility-declaration`). Returns:
    /// - `None` ⇒ the loop should `continue` (the suspicion was resolved without a conclusion — either
    ///   a fresh refactorize to retry on exact data, or row `p` tabooed as spurious);
    /// - `Some(Status::Infeasible)` ⇒ a **verified** Farkas ray (`farkas_ray_is_valid`) certifies the
    ///   primal is infeasible — declare it, with the validated ray seeded for [`finish`].
    ///
    /// Never returns `Unbounded`: a dual no-entering is a *primal-infeasibility* signal, never a
    /// primal-unboundedness one (primal unboundedness is a dual-*infeasibility* condition, caught
    /// earlier in phase 1). The two are not interchangeable.
    fn dual_handle_no_entering(&mut self, p: usize, leave_at: NonbasicAt) -> Option<Status> {
        // Step 1: if the data may be drifted (we have pivoted since the last from-scratch factor),
        // a fresh refactorize can make the spurious no-entering disappear — the basis is fine, the
        // eta chain merely misled the ratio test. Reinvert, resync the basic values, and retry the
        // whole leaving/ratio step on exact data. (`refactorize_basis` sets `dual_fresh_factors` and
        // clears taboos.) No iteration is consumed; the next loop turn re-picks row `p` on fresh data.
        if !self.dual_fresh_factors {
            self.refactorize_basis();
            if self.singular_basis {
                // Singular refactorize (#210): cannot reinvert — the loop will see
                // `singular_basis` at its top and exit with `IterationLimit`.
                return Some(Status::IterationLimit);
            }
            self.recompute_basic_values();
            return None; // continue: retry on the fresh basis
        }

        // Step 2: still no entering on freshly-factorized, exact data. Reconstruct the Farkas ray
        // `y = sign·B⁻ᵀe_p` and verify it actually certifies primal infeasibility (the box-interval
        // proof — our analog of HiGHS `proofOfPrimalInfeasibility`).
        let sign = match leave_at {
            NonbasicAt::Lower => 1.0,
            NonbasicAt::Upper => -1.0,
            NonbasicAt::Zero => 1.0,
        };
        let mut e = vec![0.0; self.m];
        e[p] = 1.0;
        let mut ray = vec![0.0; self.m];
        self.basis_fact.btran(&e, &mut ray);
        for yi in &mut ray {
            *yi *= sign;
        }

        let valid = farkas_ray_is_valid(self.lp, &ray, self.opts.feasibility_tol);
        if valid {
            // Verified: the primal genuinely has no feasible point. Declare, seeding the ray for
            // `finish` (which reconstructs it identically — one BTRAN, the lazy #141 path).
            self.farkas_seed = Some((p, sign));
            Some(Status::Infeasible)
        } else {
            // Spurious: the "proof" does not prove out (the bogus-ray case — DSE `greenbea`). Taboo
            // row `p` so it is not re-picked, and continue solving on a different infeasible row.
            self.dual_taboo_rows[p] = true;
            None // continue
        }
    }

    /// **#14 safeguard — no leaving candidate.** [`dual_choose_leaving`] found no (non-tabooed)
    /// infeasible row. Decide what that means without ever declaring Optimal on an infeasible point:
    /// - genuinely primal feasible ⇒ `Some(Status::Optimal)` (the common, benign case);
    /// - infeasible but masked by taboos, on possibly-drifted data ⇒ refactorize + clear taboos, then
    ///   `None` (re-pick on fresh data — a transient taboo/drift dissolves here);
    /// - infeasible and still masked **after** a fresh refactorize ⇒ every infeasible row's ray failed
    ///   the proof on exact data and none had an entering: the dual cannot make honest progress ⇒
    ///   `Some(Status::IterationLimit)` (never a false Optimal, never a false Infeasible).
    fn dual_recheck_feasibility(&mut self) -> Option<Status> {
        if self.primal_infeasibility() <= 0.0 {
            return Some(Status::Optimal); // feasible + dual-feasible ⇒ optimal
        }
        // #343: a no-candidate CHUZR must never be caused by a *cycle* taboo masking the last infeasible
        // row — that would be a false IterationLimit (the un-tabooed solve still has a move). Drop the
        // one-iteration cycle mask before re-deciding so the recheck assesses the true infeasible set.
        // (The taboo's job is to deflect the *next* pivot, not to permanently hide a row; once CHUZR has
        // already found nothing, the deflection is spent.)
        let had_cycle_taboo = self.dual_cycle_taboo.iter().any(|&t| t);
        if had_cycle_taboo {
            self.dual_cycle_taboo.iter_mut().for_each(|t| *t = false);
            return None; // continue: re-pick with the cycle mask lifted (the row is still infeasible)
        }
        // Still infeasible, but no non-tabooed leaving row. If the data may be drifted or taboos are
        // masking the only infeasible rows, a fresh refactorize (which clears taboos) lets us re-pick.
        if !self.dual_fresh_factors {
            self.refactorize_basis();
            if self.singular_basis {
                // Singular refactorize (#210): cannot reinvert — exit gracefully.
                return Some(Status::IterationLimit);
            }
            self.recompute_basic_values();
            return None; // continue: re-pick on the fresh, un-tabooed basis
        }
        // Fresh data, infeasible, yet every infeasible row is tabooed (each gave a bogus ray AND had no
        // entering): no honest dual move remains. Stop without a false conclusion.
        Some(Status::IterationLimit)
    }

    /// Choose the leaving basic variable for a dual pivot. Returns the basis row `p`, the bound it
    /// must snap to ([`NonbasicAt::Lower`] if below its lower bound, [`NonbasicAt::Upper`] if above its
    /// upper), and the **signed** infeasibility `Δ = bound − x_p` (how far and which way the leaving
    /// variable must move). `None` when every (non-tabooed) basic variable is within `feasibility_tol`
    /// of its box — primal feasible, so the dual is done.
    ///
    /// The selection metric depends on [`Options::edge_weight`]:
    /// - [`EdgeWeightMode::DualDantzig`] — the **most primal-infeasible** row (raw `|Δ|`). Cheap, the
    ///   #137 spine's rule.
    /// - [`EdgeWeightMode::DualSteepestEdge`] (#139) — the row maximizing `Δ² / wᵢ`, where
    ///   `wᵢ ≈ ‖B⁻ᵀeᵢ‖²` is the reference edge weight: infeasibility **per unit edge norm**, the dual
    ///   steepest-edge rule. Fewer pivots on the hard tier (`dual-driver-design`). Picking the score as
    ///   `Δ²/wᵢ` (not `|Δ|/√wᵢ`) keeps the comparison division-and-multiply-only — no per-row `sqrt`.
    ///
    /// Both gate a row on its raw violation exceeding `feasibility_tol`, so the candidate set is
    /// identical; only the tiebreak/preference among infeasible rows differs.
    ///
    /// **#14 safeguard:** rows in [`dual_taboo_rows`](Self::dual_taboo_rows) are skipped — a row whose
    /// no-entering Farkas ray failed the infeasibility proof on the current fresh basis is not re-picked
    /// (HiGHS's `kFailedInfeasibilityProof` taboo), so the solve continues on a different infeasible row.
    ///
    /// **#343.** Whether row `i` is currently cycle-tabooed by the visited-basis detector. `false` off
    /// the dual path (the mask is empty), so CHUZR's skip check is panic-free everywhere.
    #[inline]
    fn dual_cycle_tabooed(&self, i: usize) -> bool {
        self.dual_cycle_taboo.get(i).copied().unwrap_or(false)
    }

    /// **#343.** Whether some infeasible basic row **other than `except`** exists that the visited-basis
    /// taboo could fall back to (skipping rows already #14- or cycle-tabooed). Used to refuse a
    /// cycle-taboo that would mask the *only* remaining infeasible row — which would manufacture a false
    /// `IterationLimit` (the un-tabooed solve would not stop there). A plain scan against the same
    /// violation bar CHUZR uses; cheap relative to the per-pivot BTRAN/FTRAN.
    fn has_alternative_infeasible_row(&self, except: usize) -> bool {
        let feas = self.opts.feasibility_tol;
        (0..self.m).any(|i| {
            if i == except || self.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                return false;
            }
            let b = self.basis[i];
            let x = self.x[b];
            self.lo[b] - x > feas || x - self.hi[b] > feas
        })
    }

    /// **#343 backstop:** rows in [`dual_cycle_taboo`](Self::dual_cycle_taboo) are skipped too — the
    /// visited-basis detector flagged that row's pivot as closing a live cycle, so it is masked for one
    /// CHUZR pass to force a different leaving choice.
    /// Returns the chosen `(row, snap-bound, Δ)` plus a `pe_overrode` flag: `true` when the #513
    /// positive-edge compatibility preference picked a **different** row than the plain base-pricer
    /// (Dantzig/DSE) max would have — the non-vacuity signal the validated wrapper folds into
    /// [`positive_edge_overrides`](Self::positive_edge_overrides). `false` whenever positive-edge is
    /// off, in the Bland path, or the compatible preference coincided with the base max.
    fn dual_choose_leaving(&self) -> Option<(usize, NonbasicAt, f64, bool)> {
        let feas = self.opts.feasibility_tol;

        // **Bland anti-cycling override** (#185, mirrors the primal [`price`](Self::price) Bland switch).
        // After many iterations the dual loop is presumed stuck in a degenerate cycle — zero-length
        // dual steps over a near-degenerate vertex, where which *equally valid* factorization the loop
        // runs over decides termination (issue #185). Bland's rule guarantees termination on the dual
        // exactly as on the primal: pick the **lowest-index** infeasible basic variable to leave (and
        // the ratio test breaks its entering tie by lowest index too). Deterministic, order-independent.
        // Tabooed rows (#14) are still skipped so a Bland pass can't re-pick a spurious-no-entering row.
        // Positive-edge does NOT apply in the Bland path — anti-cycling termination must own the choice
        // (and stay lowest-index), so the degeneracy steering is suppressed here.
        if self.dual_bland_active() {
            for i in 0..self.m {
                if self.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                    continue;
                }
                let b = self.basis[i];
                let x = self.x[b];
                if self.lo[b] - x > feas {
                    return Some((i, NonbasicAt::Lower, self.lo[b] - x, false));
                }
                if x - self.hi[b] > feas {
                    return Some((i, NonbasicAt::Upper, self.hi[b] - x, false));
                }
            }
            return None;
        }

        // #513 positive-edge is active only when the partition is armed and the effective band factor
        // `psi < 1` (psi ≥ 1 disables the preference — the off-as-tie-break config; `None` ⇒ the armed
        // default POSITIVE_EDGE_DEFAULT_PSI). When active we track the best *compatible* candidate
        // separately so the gated preference can choose between it and the base max after the scan.
        let pe_psi = if self.positive_edge_compatible.is_empty() {
            None
        } else {
            let psi = self
                .opts
                .dual_positive_edge_psi
                .unwrap_or(POSITIVE_EDGE_DEFAULT_PSI);
            (psi < 1.0).then_some(psi)
        };

        // Normal (non-Bland) selection: Dantzig raw violation, or DSE `Δ²/wᵢ`.
        let dse = !self.dse_weight.is_empty();
        let mut best_row = None;
        let mut best_score = 0.0_f64; // Dantzig: worst raw violation; DSE: worst Δ²/wᵢ
        let mut best_comp_row = None; // best *compatible* candidate (positive-edge only)
        let mut best_comp_score = 0.0_f64;
        for i in 0..self.m {
            if self.dual_taboo_rows[i] || self.dual_cycle_tabooed(i) {
                // #14 spurious-no-entering row, or #343 cycle-taboo row — masked this pass.
                continue;
            }
            let b = self.basis[i];
            let x = self.x[b];
            let below = self.lo[b] - x; // > 0 ⇒ below lower bound
            let above = x - self.hi[b]; // > 0 ⇒ above upper bound
            // The (signed) violation past tolerance, and the bound the leaving var snaps to.
            let (viol, at, delta) = if below > feas {
                (below, NonbasicAt::Lower, self.lo[b] - x)
            } else if above > feas {
                (above, NonbasicAt::Upper, self.hi[b] - x)
            } else {
                continue; // within its box past tolerance — not a candidate
            };
            // Dantzig scores the raw violation; DSE scores it per unit edge norm (Δ²/wᵢ). The DSE
            // weight is floored at `DSE_MIN_WEIGHT` on update, so the divide is always well-posed.
            let score = if dse {
                viol * viol / self.dse_weight[i]
            } else {
                viol
            };
            if score > best_score {
                best_score = score;
                best_row = Some((i, at, delta));
            }
            // Positive-edge: among the same eligible infeasible rows, track the best *compatible* one
            // (a non-degenerate-step pivot). This never adds an ineligible row — the same-optimum
            // contract — it only re-orders the choice among already-eligible candidates.
            if pe_psi.is_some() && self.positive_edge_compatible[i] && score > best_comp_score {
                best_comp_score = score;
                best_comp_row = Some((i, at, delta));
            }
        }
        // Gated preference (CLP A2): prefer the best compatible row when its merit clears the
        // psi-relaxed bar `psi · best_incompatible` — i.e. accept a compatible row whose base merit is
        // up to `1/psi×` worse than the incompatible best, trading that much pricing quality for a
        // guaranteed productive (non-degenerate) step. Falls back to the base max otherwise.
        if let (Some(psi), Some(comp)) = (pe_psi, best_comp_row)
            && best_comp_score >= psi * best_score
        {
            let pe_overrode = best_row.map(|(i, ..)| i) != Some(comp.0);
            return Some((comp.0, comp.1, comp.2, pe_overrode));
        }
        best_row.map(|(i, at, delta)| (i, at, delta, false))
    }

    /// Choose the leaving row **and BTRAN it** (`ρ = B⁻ᵀe_p` left in `rho_buf` for the caller's
    /// pivot-row projection), applying the DSE **write-back-on-select** drift control. Returns the same
    /// `(p, at, Δ)` as [`dual_choose_leaving`](Self::dual_choose_leaving); `None` at optimality.
    ///
    /// Under [`EdgeWeightMode::DualSteepestEdge`] this is HiGHS's *entire* DSE drift control: pick the
    /// candidate by the cheap weight, form the exact `‖B⁻ᵀe_p‖² = ρᵀρ` from its BTRAN (free — that BTRAN
    /// is the pivot row the dual loop needs anyway), and if the cheap weight had rotted to below
    /// [`DSE_ACCEPT_RATIO`] of the exact (so the row looked over-attractive), **write back** the exact
    /// weight and **re-choose**. Each write-back strictly raises that row's weight to its exact value,
    /// so a row is rejected at most once and the loop terminates in `≤ m` re-choices ([`DSE_MAX_RECHOOSE`]
    /// caps it as a paranoia backstop). The accepted row's `ρ` is the one left in `rho_buf`.
    ///
    /// Under [`EdgeWeightMode::DualDantzig`] (no DSE weights) there is nothing to validate, so it is a
    /// single `dual_choose_leaving` + the one BTRAN the pivot row needs — identical to before.
    fn dual_choose_leaving_validated(&mut self) -> Option<(usize, NonbasicAt, f64)> {
        let dse = !self.dse_weight.is_empty();
        let max_rechoose = DSE_MAX_RECHOOSE_PER_M * self.m as u32;
        let mut rechoices = 0u32;
        // #22 smart trigger: track the worst per-candidate weight divergence this CHUZR. Reset to 1.0
        // (no divergence) and updated below from the same `exact` vs cheap the accept-threshold forms —
        // free. Only consulted when `dual_dse_smart_refresh` is armed; harmless to maintain otherwise.
        self.dse_max_divergence = 1.0;
        loop {
            // #574 scan-share probe: each loop turn runs one full O(m) `dual_choose_leaving` sweep
            // (the terminal turn that finds no candidate still scans all m rows, so the count + wall
            // attribution must include it — record before the `?`-exit). Pure measurement: the two clock
            // reads + the counter compile out of a default release build entirely.
            #[cfg(feature = "stats")]
            let chuzr_t0 = std::time::Instant::now();
            let chosen = self.dual_choose_leaving();
            #[cfg(feature = "stats")]
            {
                self.chuzr_sweep_calls += 1;
                self.chuzr_sweep_nanos += chuzr_t0.elapsed().as_nanos() as u64;
            }
            let (p, at, delta, pe_overrode) = chosen?;
            // BTRAN the candidate's e_p → ρ in `rho_buf`; rho_sq = exact ‖B⁻ᵀe_p‖².
            #[cfg(feature = "ftran-profile")]
            let vbtran_t0 = std::time::Instant::now();
            let exact = self.btran_leaving_row(p);
            #[cfg(feature = "ftran-profile")]
            {
                self.validation_btran_nanos += vbtran_t0.elapsed().as_nanos() as u64;
            }
            if dse {
                // #424 per-role density instrumentation (observation only — zero behavior change). The
                // validation BTRAN's result `ρ=B⁻ᵀe_p` now sits in `rho_buf`; record its support so we can
                // size how many are sparse-yet-forced-dense by the shared `btran_density` EWMA. "Sparse-
                // routable" mirrors `SparseVec::is_sparse(K_HYPER_BTRAN)`: result density below the gate.
                //
                // #532: pure measurement — gated behind `#[cfg(feature = "stats")]` so the `len`/density
                // scan compiles out of a default release build. This block ran every CHUZR once #16 made
                // dual+DSE the compiled default; the load-bearing `dse_max_divergence` below stays always-on.
                #[cfg(feature = "stats")]
                {
                    let support = self.rho_buf.index.len();
                    self.validation_btran_count += 1;
                    self.validation_btran_support_sum += support as u64;
                    let density = if self.m == 0 {
                        0.0
                    } else {
                        support as f64 / self.m as f64
                    };
                    if density < crate::basis::K_HYPER_BTRAN {
                        self.validation_btran_sparse_routable += 1;
                    }
                }
                // Observe the divergence of the cheap weight from the exact — both directions (a rotted-
                // *large* weight never trips the accept-threshold but still signals broad rot worth a
                // refresh). The accept-threshold below only checks the one-sided under-estimate.
                let cheap = self.dse_weight[p];
                if cheap > 0.0 && exact > 0.0 {
                    let ratio = (cheap / exact).max(exact / cheap);
                    if ratio > self.dse_max_divergence {
                        self.dse_max_divergence = ratio;
                    }
                }
            }
            if !dse || rechoices >= max_rechoose {
                // Dantzig, or the backstop — accept this candidate.
                if pe_overrode {
                    self.positive_edge_overrides += 1; // #513 non-vacuity: PE picked over the base max
                }
                return Some((p, at, delta));
            }
            // Reject iff the cheap weight rotted *too small* (one-sided: only an under-estimate makes a
            // row spuriously win Δ²/w). Write back the exact weight and re-choose.
            if self.dse_weight[p] < DSE_ACCEPT_RATIO * exact {
                self.dse_weight[p] = exact.max(DSE_MIN_WEIGHT);
                rechoices += 1;
                self.dse_rechooses += 1; // #334 storm diagnostic (total across the solve)
                continue;
            }
            if pe_overrode {
                self.positive_edge_overrides += 1; // #513 non-vacuity: PE picked over the base max
            }
            return Some((p, at, delta));
        }
    }

    /// DSE step 1: form the **DSE column** `τ = B⁻¹ρ` (cached in `dse_tau`) from the `ρ = B⁻ᵀe_p` left
    /// in `rho_buf` by the accepting [`btran_leaving_row`](Self::btran_leaving_row) — one extra FTRAN,
    /// DSE's whole marginal cost over Dantzig. Hyper-sparse when `ρ` is sparse. The exact pivotal weight
    /// `ρᵀρ` is **not** formed here — it was already returned by `btran_leaving_row` for the CHUZR
    /// validation. No-op under Dantzig (`dse_weight` empty). `dual-driver-design`, the DSE recurrence.
    fn dse_form_tau(&mut self) {
        if self.dse_weight.is_empty() {
            return;
        }
        self.basis_fact
            .ftran_sparse(&self.rho_buf, &mut self.dse_tau);
    }

    /// DSE step 2 (`dual-driver-design`, the recurrence): update the reference weights after a pivot
    /// with leaving row `p`, entering-column FTRAN image `col = â_q = B⁻¹a_q` (so `α_p = col[p]` is the
    /// pivot), and whether a refactorize fired since `τ` was formed. The leaving weight `w[p]` going in
    /// is already CHUZR-validated against the exact `ρᵀρ` (see [`dse_update`](Self::dse_update)).
    ///
    /// The rank-1 Forrest–Goldfarb sweep over the rows where `â_q` is nonzero:
    /// ```text
    /// γ_new  = w[p] / α_p²;   Kai = −2 / α_p
    /// for i ≠ p with α_i ≠ 0:  w[i] += α_i·(γ_new·α_i + Kai·τ[i]);  w[i] = max(DSE_MIN_WEIGHT, w[i])
    /// w[p] = max(γ_new, DSE_MIN_WEIGHT)       # the NEW row-p weight (new-basis ‖B̄⁻ᵀe_p‖²)
    /// ```
    /// `τ = B⁻¹ρ` was cached in `dse_tau` by the capture.
    ///
    /// **Input weight is already validated by CHUZR.** With the write-back-on-select drift control, the
    /// leaving row's `w[p]` was validated against the exact `ρᵀρ` *before* this pivot was accepted (and
    /// written back to the exact value if it had rotted). So the recurrence consumes `w[p]` directly —
    /// no post-pivot honest check, no failure counting, no recompute. This is HiGHS's mechanism: the
    /// only weight validation is at selection time.
    ///
    /// **Refactorize guard:** a refactorize rebuilds the *factorization* of the **same** basis `B`, so
    /// `τ` (formed from `ρ` against the pre-refactorize factor) is the same vector mathematically — but
    /// it came from a *drifted* factor (drift is why the refactorize fired), so it may be inaccurate.
    /// Rather than feed a possibly-noisy `τ` into the rank-1 sweep over **all** rows, skip the sweep and
    /// set only the pivotal row's new weight `w[p] = w[p] / α_p²` (the same `γ_new` the sweep would have
    /// produced for row `p`). The other rows keep their last good weights — the next time any of them is
    /// a leaving candidate, CHUZR re-validates it against the exact norm anyway.
    fn dse_update(&mut self, p: usize, col: &[f64], refactorized: bool) {
        let alpha_p = col[p];
        let w_p_in = self.dse_weight[p]; // already CHUZR-validated against the exact ρᵀρ
        // A near-zero pivot would have refactorized in `apply_step`; guard anyway so the recurrence is
        // always well-posed.
        if refactorized || alpha_p == 0.0 {
            let gamma_new = if alpha_p == 0.0 {
                w_p_in
            } else {
                w_p_in / (alpha_p * alpha_p)
            };
            self.dse_weight[p] = gamma_new.max(DSE_MIN_WEIGHT);
            return;
        }

        let gamma_new = w_p_in / (alpha_p * alpha_p);
        let kai = -2.0 / alpha_p;
        let tau = &self.dse_tau.values; // dense-readable, 0 off τ's support
        for (i, &alpha_i) in col.iter().enumerate() {
            if alpha_i == 0.0 || i == p {
                continue; // p is set below; skip dead rows (hyper-sparse-friendly)
            }
            // The Forrest–Goldfarb additive update `β̄ᵢ = wᵢ − 2(αᵢ/αₚ)τᵢ + (αᵢ/αₚ)²·wₚ`, floored at the
            // hard minimum — exactly HiGHS's `updateDualSteepestEdgeWeights` (floor-only, no max-cap and
            // no `(αᵢ/αₚ)²·wₚ` lower-bound clamp). The quadratic term `gamma_new·αᵢ²` IS a valid
            // same-basis lower bound in exact arithmetic, but clamping *up to* it (#221, the
            // [[2026-06-10-dse-greenbea-ceiling]] "beyond HiGHS" clamp) is **actively harmful**: when the
            // pivot `αₚ` is tiny, `γ_new = wₚ/αₚ²` is enormous, so the clamp forces *every* touched row up
            // to an enormous value → the weight vector overflows to `+inf` within a few iterations, those
            // rows score `viol²/∞ = 0`, go invisible to CHUZR, and the dual stalls (greenbea). The
            // intended tiny-pivot guard is the CHUZR accept-reject (`DSE_ACCEPT_RATIO`, already present),
            // which recomputes the leaving-row weight exactly and re-chooses — not a per-row clamp.
            let w = self.dse_weight[i] + alpha_i * kai * tau[i] + gamma_new * alpha_i * alpha_i;
            self.dse_weight[i] = w.max(DSE_MIN_WEIGHT);
        }
        // The new row-p weight is the new-basis norm γ_new (NOT exact_wp — that was the old basis).
        self.dse_weight[p] = gamma_new.max(DSE_MIN_WEIGHT);
    }

    /// **#22 DSE weight-rot guard — exact whole-vector recompute.** Refresh every reference edge weight
    /// to its **exact** value `wᵢ = ‖B⁻ᵀeᵢ‖²` (one unit-`eᵢ` BTRAN per row), discarding the round-off the
    /// [`dse_update`](Self::dse_update) Forrest–Goldfarb recurrence accumulates across a long pivot chain.
    /// This is the missing complement to the lazy per-row CHUZR write-back ([`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated)):
    /// the write-back fixes only the *chosen* row, so when **many** rows have rotted at once the CHUZR
    /// storms (re-choosing ~20×/iter on `greenbea`) — a full refresh resets the rot so subsequent CHUZRs
    /// stop storming (perf #339/#376). **Expensive (m BTRANs) — fire rarely**, on a divergence trigger, so
    /// the amortized cost is well below the storm it removes. No-op under Dantzig (`dse_weight` empty).
    fn recompute_dse_weights(&mut self) {
        if self.dse_weight.is_empty() {
            return;
        }
        for i in 0..self.m {
            let exact = self.btran_leaving_row(i);
            self.dse_weight[i] = exact.max(DSE_MIN_WEIGHT);
        }
    }

    /// **#513 positive-edge — deterministic random weight `ρ_j ∈ [−`[`POSITIVE_EDGE_RHO_SCALE`]`,
    /// +`[`POSITIVE_EDGE_RHO_SCALE`]`]`** for a dual-degenerate column `j`, seeded by
    /// [`POSITIVE_EDGE_SEED`] (ADR 0003 — no wall-clock randomness). A SplitMix64 finalizer on
    /// `PE_SEED ⊕ j` mapped to `(−1, 1)` then scaled — a pure function of `j`, so the random aggregate
    /// is reproducible across runs and never aliases the #223 perturbation stream.
    fn positive_edge_rho(j: usize) -> f64 {
        let h = column_hash(j ^ (POSITIVE_EDGE_SEED as usize));
        // 53-bit mantissa → [0,1) → (−1,1), then scale. An exact 0 merely drops one column from the
        // random combination, which the probabilistic guarantee tolerates.
        let unit = ((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        unit * POSITIVE_EDGE_RHO_SCALE
    }

    /// **#513 positive-edge — rebuild the per-row compatibility partition** from the source-verified dual
    /// algorithm (COIN-OR CLP `ClpPESimplex`/`ClpPEDualRowSteepest`):
    ///
    /// 1. **Dual-degenerate set** `D = {nonbasic j : |d̄_j| ≤ `[`POSITIVE_EDGE_EPS_DEGEN`]`}` (the
    ///    nonbasic columns whose near-zero reduced cost makes their dual step degenerate). Basic columns
    ///    are excluded — their maintained `d̄` is pinned to 0 but they are not where dual degeneracy lives.
    /// 2. **Random aggregate** `wDual = Σ_{j∈D} ρ_j·A_j` — each degenerate column's **structural** column
    ///    (`self.cols[j]`; a logical/slack is its `(i, −1)` unit) scaled by the seeded
    ///    [`positive_edge_rho`](Self::positive_edge_rho) and summed into one row-space vector (`A_D·ρ`).
    /// 3. **One FTRAN** `wDual ← B⁻¹·wDual` — the *whole* per-refresh cost: a single triangular solve of
    ///    the aggregate, *not* a solve per candidate.
    /// 4. **Per-row flag** `compatible[i] = |wDual[i]| < `[`POSITIVE_EDGE_EPS_COMPAT`]. A true component
    ///    in the degenerate subspace gives a non-zero `wDual[i]` with probability 1 (a random `ρ` can't
    ///    cancel it), so near-zero ⇒ compatible: the classification is exact up to a measure-zero
    ///    false-positive set — *not* an edge-norm approximation (the #456 caution does not apply).
    ///
    /// Called on the [`POSITIVE_EDGE_CADENCE`] cadence (and forced after a refactorize via
    /// [`positive_edge_next_refresh`](Self::positive_edge_next_refresh)) — *not* per pivot, so the one
    /// FTRAN amortizes. No-op (and unallocated) unless [`Options::dual_positive_edge`] is armed. Requires
    /// the maintained reduced costs to be valid (the dual loop ensures `dual_d_valid` before calling).
    fn positive_edge_refresh(&mut self) {
        if self.positive_edge_compatible.is_empty() {
            return; // not armed
        }
        // 1.+2. Aggregate the dual-degenerate nonbasic columns into the row-space vector A_D·ρ,
        // reusing the owned `positive_edge_agg` scratch (#570 — cleared, not reallocated each refresh).
        let mut agg = std::mem::take(&mut self.positive_edge_agg);
        agg.iter_mut().for_each(|v| *v = 0.0);
        for j in 0..self.ntot {
            // D is over nonbasic, dual-degenerate columns only. (Basic columns carry a pinned d̄ = 0
            // and are not where dual degeneracy lives, so they must be excluded.)
            if !matches!(self.status[j], VarStatus::Nonbasic(_))
                || self.dual_d[j].abs() > POSITIVE_EDGE_EPS_DEGEN
            {
                continue;
            }
            let rho = Self::positive_edge_rho(j);
            for &(row, val) in &self.cols[j] {
                agg[row] += rho * val;
            }
        }
        // 3. One FTRAN: wDual ← B⁻¹·(A_D·ρ), into the reused `positive_edge_w` result buffer.
        let mut wdual = std::mem::take(&mut self.positive_edge_w);
        self.basis_fact.ftran(&agg, &mut wdual);
        // 4. Per-row compatibility flag from the FTRAN image.
        for (i, flag) in self.positive_edge_compatible.iter_mut().enumerate() {
            *flag = wdual[i].abs() < POSITIVE_EDGE_EPS_COMPAT;
        }
        self.positive_edge_w = wdual;
        self.positive_edge_agg = agg;
    }

    /// **#22 smart trigger — periodic-reset cadence (the rare backstop).** The maximum number of pivots
    /// between exact weight recomputes, `max(`[`DSE_RECOMPUTE_PERIOD_MIN`]`, m/`[`DSE_RECOMPUTE_PERIOD_DIVISOR`]`)`
    /// — a floor of `250` with a problem-relative `m/25` term. Set deliberately **above** the refactorize
    /// cadence (~`DEFAULT_ETA_BUDGET` pivots), so the refactorize-tied exact recompute (layer 3) is the
    /// de-facto periodic reset and this floor only fires on an unusually long stretch between rebuilds.
    /// Each recompute is `m` BTRANs, so the floor must stay rare — firing it every `25` pivots (the old
    /// value, a mistaken mapping of HiGHS's *cheap* Devex framework reset onto our *exact* m-BTRAN pass) made
    /// smart-#22 wall-negative (#396). (`dse-weight-refresh`; #396 cost correction.)
    fn dse_recompute_period(&self) -> u64 {
        DSE_RECOMPUTE_PERIOD_MIN.max(self.m as u64 / DSE_RECOMPUTE_PERIOD_DIVISOR)
    }

    /// Whether the dual loop should use **Bland's anti-cycling rule** — the same trigger shape as the
    /// primal ([`price`](Self::price)): only after enough iterations that a non-degenerate solve would
    /// have finished, so a still-running loop is presumed cycling. Bland then guarantees termination at
    /// the cost of slower (lowest-index) pivots, so it must stay off the fast path until then. The
    /// trigger is overridable via [`Options::dual_bland_iters`] (default `None` = `ntot·8 + 200`),
    /// the seam the anti-cycling gate uses to force the Bland path on a real instance (#185).
    fn dual_bland_active(&self) -> bool {
        let trigger = self
            .opts
            .dual_bland_iters
            .unwrap_or((self.ntot as u64) * 8 + 200);
        self.iters > trigger
    }

    /// **#50: full recompute of the maintained reduced costs** — one dense cost-BTRAN
    /// (`y = B⁻ᵀ c_B`) plus a per-column dot, exactly the work the dual loop used to do every
    /// iteration, now paid only on a stale vector (startup and after each from-scratch
    /// refactorize). Basic columns are pinned to an exact `0.0` (their `d̄` is zero by definition;
    /// the recompute would only produce round-off noise the ratio test never reads).
    fn recompute_dual_reduced_costs(&mut self) {
        // `self.cost` is immutable for this computation; take it out so the `&self` calls don't
        // alias the `&mut self.dual_d` writes, then restore (a Vec move each way, zero-copy).
        let cost = std::mem::take(&mut self.cost);
        let y = self.btran(&cost);
        let mut d = std::mem::take(&mut self.dual_d);
        for (k, dk) in d.iter_mut().enumerate() {
            *dk = match self.status[k] {
                VarStatus::Basic => 0.0,
                VarStatus::Nonbasic(_) => self.reduced_cost(k, &cost, &y),
            };
        }
        self.dual_d = d;
        self.cost = cost;
        self.dual_d_valid = true;
    }

    /// **#50: per-pivot update of the maintained reduced costs**, from the pivotal row the dual
    /// iteration already computed for its ratio test (still in `alpha_buf` — the caller runs this
    /// *before* `notify_pricer` overwrites it). The duals move by `y ← y + delta·ρ_p` with
    /// `delta = d̄_q/α_pq` (the value that zeroes the entering `d̄_q`), so every column moves by
    /// `d̄_j ← d̄_j − delta·α_pj`:
    ///
    /// - basic `j` (≠ leaving) stay 0 — their `α_pj = (B⁻¹a_j)_p = (e_i)_p = 0` exactly, so the
    ///   touched-support walk merely adds round-off noise there, which the ratio test never reads
    ///   (it skips basic columns) and the next refactorize-recompute re-pins to `0.0`;
    /// - the **leaving** variable (basic in row `p`, `α = 1`) gets exactly `−delta`;
    /// - the **entering** `q` gets exactly `0` (that is how `delta` was chosen).
    ///
    /// O(|pivot-row support|) via `alpha_touched` when the sparse scatter filled it, O(ntot)
    /// after a dense sweep — either way no BTRAN and no per-column dots.
    fn dual_update_reduced_costs(&mut self, q: usize, leaving_var: usize) {
        let alpha = std::mem::take(&mut self.alpha_buf);
        let delta = self.dual_d[q] / alpha[q];
        if delta != 0.0 {
            if self.alpha_dense {
                for (dj, &aj) in self.dual_d.iter_mut().zip(&alpha) {
                    if aj != 0.0 {
                        *dj -= delta * aj;
                    }
                }
            } else {
                for &j in &self.alpha_touched {
                    self.dual_d[j as usize] -= delta * alpha[j as usize];
                }
            }
        }
        // Exact pivotal values, independent of the loop above (which may have touched both).
        self.dual_d[q] = 0.0;
        self.dual_d[leaving_var] = -delta;
        self.alpha_buf = alpha;
    }

    /// The **dual ratio test** (#131 spine): given the bound the leaving variable snaps to, the
    /// signed primal infeasibility `delta_p = bound_p − x_p`, the leaving row's pivotal row `α_pj`,
    /// and the reduced costs `d̄_j`, choose the entering variable `q` that bounds the dual step while
    /// keeping every reduced cost valid-signed (dual feasibility).
    ///
    /// **Eligibility & sign (bounded-variable dual).** As the leaving variable is driven to its
    /// violated bound the dual step `θ_D ≥ 0` grows; each nonbasic `d̄_j` moves by `−θ_D·s·α_pj`,
    /// where `s = +1` if `p` leaves **at its lower bound** (it was below, must rise) and `s = −1` if at
    /// its **upper** (was above, must fall). A nonbasic `j` is **eligible** iff that motion drives its
    /// reduced cost toward (not away from) the zero that would break dual feasibility:
    /// - `j` at its **lower** bound (`d̄_j ≥ 0`) is eligible iff `s·α_pj < 0` (so `d̄_j` falls to 0);
    /// - `j` at its **upper** bound (`d̄_j ≤ 0`) is eligible iff `s·α_pj > 0` (so `d̄_j` rises to 0);
    /// - a **free** nonbasic (`d̄_j = 0`) is immediately blocking — its ratio is 0 (it would go
    ///   infeasible at once), so it enters first if present.
    ///
    /// The entering `q` is the eligible `j` with the **smallest ratio** `|d̄_j / α_pj|` — the first
    /// reduced cost to reach 0. Among ties we keep the **largest |α_pj|** (the stable pivot, mirroring
    /// the primal [`Standard`] tiebreak). The returned `(q, dir, t)` is the entering variable, its
    /// primal direction, and the primal step `t = |delta_p / α_pq|` that snaps `x_p` exactly onto its
    /// bound. `None` ⇒ no eligible column ⇒ dual unbounded ⇒ primal infeasible.
    ///
    /// **#308:** `alpha` must be the pivot row [`project_pivot_row`](Self::project_pivot_row) just
    /// filled — when the sparse scatter produced it (`alpha_dense == false`) the scan walks only the
    /// recorded `alpha_touched` support instead of all `ntot` entries, bit-identically (see the
    /// branch comment in the body; the same gating the #50 reduced-cost update uses).
    fn dual_ratio_test(
        &self,
        leave_at: NonbasicAt,
        delta_p: f64,
        alpha: &[f64],
        d: &[f64],
    ) -> Option<(usize, f64, f64)> {
        let feas = self.opts.feasibility_tol;
        // s: the sign the dual step applies through the pivotal row (see the doc above).
        let s = match leave_at {
            NonbasicAt::Lower => 1.0,
            NonbasicAt::Upper => -1.0,
            NonbasicAt::Zero => unreachable!("a leaving basic snaps to a finite bound, never Zero"),
        };

        // Under Bland anti-cycling, break ratio ties by **lowest column index** (the first `j`
        // reaching the minimum ratio), not by largest pivot — the entering half of the dual Bland rule
        // that, with the lowest-index leaving row, guarantees termination (#185).
        let bland = self.dual_bland_active();

        // #359 largeAlpha: a wider Harris pivot-quality band, off the Bland path (Bland's lowest-index
        // rule must stand). Two passes over the same candidate set — find `t_min`/`maxα`, then enter the
        // largest-pivot candidate within the relative band `τ·(1+t_min)` that clears the stable-pivot
        // floor `min(0.1·maxα, 1)`. Falls through to the exact single-pass test when no such candidate
        // beats the plain minimum (so it never *weakens* the pick).
        if let Some(tau) = self.opts.dual_pivot_growth
            && !bland
            && let Some(q) = self.dual_choose_entering_large_alpha(s, alpha, d, tau)
        {
            let signed = delta_p / -alpha[q];
            let dir = if signed >= 0.0 { 1.0 } else { -1.0 };
            return Some((q, dir, signed.abs()));
        }

        let mut best: Option<(usize, f64, f64)> = None; // (j, ratio, |α_pj|)
        // #308: when the sparse scatter filled `alpha`, its live support is exactly
        // `alpha_touched` — off-support entries are exactly `0.0` (the invariant the #50
        // reduced-cost update relies on) and the `|a| ≤ feas` guard would skip them anyway, so
        // the candidate set is unchanged. `alpha_touched` ascends in `j` (the scatter is sorted
        // by `(j, rank)` key), so the incumbent-keeping tiebreaks — largest-pivot and the Bland
        // lowest-index rule (#185) — resolve identically to the full ascending sweep:
        // bit-identical entering choice, O(|support|) instead of O(ntot).
        //
        // The dense sweep stays valid for ANY `alpha` (zeros are guard-skipped), so the walk is
        // gated on the RESULT support actually being sparse: ρ's support can pass the projection's
        // `DENSITY_DEN` switch while fanning out to a fat `alpha_touched` (degen3: ~half of ntot),
        // where the walk's indirection loses to the branch-predictable sweep (~+1% measured).
        // `4` (≤ 25% support) mirrors the projection's density-switch spirit. Pure perf gate —
        // both sides are bit-identical.
        let sparse_alpha = !self.alpha_dense && self.alpha_touched.len() * 4 <= self.ntot;
        if sparse_alpha {
            for &j in &self.alpha_touched {
                let j = j as usize;
                dual_consider_entering(&self.status, d, feas, s, bland, j, alpha[j], &mut best);
            }
        } else {
            // Dense pivot row (or fat scatter support): sweep all ntot.
            for (j, &a) in alpha.iter().enumerate() {
                dual_consider_entering(&self.status, d, feas, s, bland, j, a, &mut best);
            }
        }

        let (q, _ratio, _pivot) = best?;
        // Primal step: x_p must move by delta_p, and x_B[p] changes by −dir·α_pq·t under a step of
        // length t in direction dir of the entering variable. So dir·t = delta_p / (−α_pq); split
        // into a non-negative length and a sign.
        let signed = delta_p / -alpha[q];
        let dir = if signed >= 0.0 { 1.0 } else { -1.0 };
        let t = signed.abs();
        Some((q, dir, t))
    }

    /// **#359 largeAlpha entering selection — HiGHS's Harris pivot-quality pass.** Returns the entering
    /// `q` chosen by the *relaxed* rule, or `None` to defer to the exact smallest-ratio test (no candidate
    /// improves on it). Two passes over the eligible nonbasics in the pivotal row (same eligibility/sign
    /// as [`dual_consider_entering`]):
    ///
    /// 1. **Find `t_min` and `maxα`** — the global minimum breakpoint ratio and the largest pivot
    ///    magnitude among eligible candidates.
    /// 2. **Pick the largest pivot inside the Harris band.** Among candidates whose ratio is within
    ///    `tau·(1 + t_min)` of `t_min` (a *bounded* dual-infeasibility, Harris's relaxation), enter the
    ///    one with the largest `|α_pj|` **provided** it clears the stable-pivot floor `min(0.1·maxα, 1)`
    ///    (HiGHS `chooseFinalLargeAlpha`). A near-zero pivot is never chosen even if it has the smallest
    ///    ratio — exactly the trade the lever exists to make on degenerate rows.
    ///
    /// Returns `None` when the band's best pivot is the same column the exact test would pick (the floor
    /// admits nothing larger), so the relaxation is a strict *option*, never a regression: the caller
    /// keeps its exact path and the result is bit-identical when the lever finds no better pivot.
    fn dual_choose_entering_large_alpha(
        &self,
        s: f64,
        alpha: &[f64],
        d: &[f64],
        tau: f64,
    ) -> Option<usize> {
        let feas = self.opts.feasibility_tol;
        // Pass 1: collect eligible candidates `(j, ratio, |α|)`, tracking `t_min` and `maxα`.
        let mut cands: Vec<(usize, f64, f64)> = Vec::new();
        let mut t_min = f64::INFINITY;
        let mut max_alpha = 0.0_f64;
        let mut push = |j: usize, a: f64| {
            let VarStatus::Nonbasic(at) = self.status[j] else {
                return;
            };
            if a.abs() <= feas {
                return;
            }
            let sa = s * a;
            let eligible = match at {
                NonbasicAt::Lower => sa < 0.0,
                NonbasicAt::Upper => sa > 0.0,
                NonbasicAt::Zero => true,
            };
            if !eligible {
                return;
            }
            let ratio = (d[j] / sa).abs().max(0.0);
            let pivot = a.abs();
            t_min = t_min.min(ratio);
            max_alpha = max_alpha.max(pivot);
            cands.push((j, ratio, pivot));
        };
        let sparse_alpha = !self.alpha_dense && self.alpha_touched.len() * 4 <= self.ntot;
        if sparse_alpha {
            for &j in &self.alpha_touched {
                push(j as usize, alpha[j as usize]);
            }
        } else {
            for (j, &a) in alpha.iter().enumerate() {
                push(j, a);
            }
        }
        if cands.is_empty() {
            return None; // no eligible entering — caller's single pass returns the same `None`
        }

        // Pass 2: the stable-pivot floor and the Harris band off `t_min`.
        let floor = (0.1 * max_alpha).min(1.0);
        let band = t_min + tau * (1.0 + t_min);
        // Among candidates in the band whose pivot clears the floor, take the largest pivot (lowest
        // index breaks an exact pivot tie, for determinism). If none clears the floor, defer.
        let mut best: Option<(usize, f64)> = None; // (j, |α|)
        for &(j, ratio, pivot) in &cands {
            if ratio <= band && pivot >= floor {
                match best {
                    Some((_, bp)) if pivot <= bp => {}
                    _ => best = Some((j, pivot)),
                }
            }
        }
        best.map(|(j, _)| j)
    }

    /// **#140 bound-flipping ratio test (BFRT) — the dual long step.** The drop-in replacement for
    /// [`dual_ratio_test`](Self::dual_ratio_test) when [`Options::bound_flip_ratio`] is on. Same inputs;
    /// returns the entering `(q, dir, t)` **plus a flip set** `(j, new_side)` of *boxed* nonbasics to
    /// move to their opposite bound. On a non-boxed instance the flip set is always empty and the
    /// returned entering variable is **identical** to the standard test (BFRT degrades to it exactly),
    /// so this is inert on `degen3`/`25fv47`.
    ///
    /// **The algorithm (Maros/Koberstein; HiGHS `HEkkDualRow::chooseFinal`).** The standard test stops
    /// at the **smallest** breakpoint `t_j = |d̄_j / (s·α_pj)|` — the first nonbasic whose reduced cost
    /// would hit zero. BFRT walks the breakpoints **smallest-first** and, at each **boxed** nonbasic,
    /// **flips it** to its opposite bound instead of stopping: the flip is a primal-value jump of
    /// `±width_j` that absorbs `|α_pj|·width_j` of the leaving variable's required primal motion
    /// `|delta_p|`, *and* lets the dual step keep growing (the flipped variable is dual-feasible again on
    /// its new side). Accumulate that absorbed motion over the flipped boxed vars until it would cover
    /// `|delta_p|`; the breakpoint at which coverage is reached is the genuine **entering** variable (it
    /// does *not* flip — it enters the basis), and every boxed var crossed strictly before it flips.
    ///
    /// A **non-boxed** breakpoint (free or one-sided: no finite opposite bound) **cannot flip**, so the
    /// step stops there — that variable enters. This is exactly why the reach is the boxed fraction.
    ///
    /// **Stability.** Within the final (stopping) breakpoint the entering variable is chosen by **largest
    /// `|α_pj|`** (the dual analog of our Markowitz largest-pivot tiebreak); a near-zero pivot is skipped
    /// by the same `|α| ≤ feas` guard as the standard test. Under Bland the long step is disabled (we
    /// fall back to the single smallest-ratio pivot) so the lowest-index anti-cycling guarantee holds.
    ///
    /// Returns `(q, flip_set)` — the entering variable and the boxed nonbasics to flip — or `None`
    /// exactly when the standard test would (no eligible entering variable — the dual no-entering signal
    /// the #14 safeguard handles). The caller applies the flips, refreshes `x_B`, then computes the
    /// pivot's `(dir, t)` from the **residual** leaving-row motion (the flips have already absorbed part
    /// of `delta_p`), so the step length is never taken against the pre-flip `delta_p`.
    fn dual_ratio_test_bfrt(
        &self,
        leave_at: NonbasicAt,
        delta_p: f64,
        alpha: &[f64],
        d: &[f64],
    ) -> Option<(usize, Vec<(usize, NonbasicAt)>)> {
        let feas = self.opts.feasibility_tol;
        let s = match leave_at {
            NonbasicAt::Lower => 1.0,
            NonbasicAt::Upper => -1.0,
            NonbasicAt::Zero => unreachable!("a leaving basic snaps to a finite bound, never Zero"),
        };

        // Bland disables the long step: a single smallest-ratio pivot (lowest-index tiebreak) is what
        // guarantees termination (#185). Reuse the standard test verbatim — no flips.
        if self.dual_bland_active() {
            let (q, _dir, _t) = self.dual_ratio_test(leave_at, delta_p, alpha, d)?;
            return Some((q, Vec::new()));
        }

        // 1. Collect every eligible breakpoint `(j, ratio, |α|)` in the pivotal row — same eligibility
        //    and sign rules as `dual_consider_entering`, but we keep ALL of them (not just the min) to
        //    walk smallest-first. `total_delta = |delta_p|` is the leaving variable's full primal motion
        //    the flips + final pivot must jointly absorb.
        let total_delta = delta_p.abs();
        let mut breakpoints: Vec<(usize, f64, f64)> = Vec::new(); // (j, ratio, |α_pj|)
        let mut collect = |j: usize, a: f64| {
            let VarStatus::Nonbasic(at) = self.status[j] else {
                return;
            };
            if a.abs() <= feas {
                return; // sub-feasibility pivot can't bound the step (near-singular guard)
            }
            let sa = s * a;
            let eligible = match at {
                NonbasicAt::Lower => sa < 0.0,
                NonbasicAt::Upper => sa > 0.0,
                NonbasicAt::Zero => true,
            };
            if !eligible {
                return;
            }
            let ratio = (d[j] / sa).abs().max(0.0);
            breakpoints.push((j, ratio, a.abs()));
        };
        let sparse_alpha = !self.alpha_dense && self.alpha_touched.len() * 4 <= self.ntot;
        if sparse_alpha {
            for &j in &self.alpha_touched {
                let j = j as usize;
                collect(j, alpha[j]);
            }
        } else {
            for (j, &a) in alpha.iter().enumerate() {
                collect(j, a);
            }
        }
        if breakpoints.is_empty() {
            return None; // no eligible entering — the dual no-entering signal (#14)
        }

        // 2. Walk breakpoints smallest-ratio first. Sort by ratio; the largest-|α| stability pick is
        //    applied *within* the stopping breakpoint group (a relative-tol band on the ratio).
        breakpoints.sort_by(|a, b| a.1.total_cmp(&b.1));

        // 3. Accumulate absorbed primal motion `Σ |α_pj|·width_j` over flipped BOXED vars until it
        //    reaches `total_delta`. A non-boxed breakpoint cannot flip and ends the walk immediately.
        let mut flips: Vec<(usize, NonbasicAt)> = Vec::new();
        let mut absorbed = 0.0_f64;
        let mut entering: Option<usize> = None;
        let mut idx = 0;
        while idx < breakpoints.len() {
            // The stopping group: all breakpoints whose ratio ties this one (relative band). The
            // entering variable, if the walk stops in this group, is its largest-|α| member.
            let group_ratio = breakpoints[idx].1;
            let band = feas * (1.0 + group_ratio);
            let group_end = breakpoints[idx..]
                .iter()
                .position(|bp| bp.1 > group_ratio + band)
                .map_or(breakpoints.len(), |off| idx + off);

            // Largest-|α| candidate in this group (the stability pick if the walk stops here).
            let (best_j, _) = breakpoints[idx..group_end]
                .iter()
                .map(|&(j, _, ap)| (j, ap))
                .fold((usize::MAX, 0.0_f64), |(bj, bp), (j, ap)| {
                    if ap > bp { (j, ap) } else { (bj, bp) }
                });

            // Is every breakpoint in this group a boxed nonbasic we could flip past? If even one is
            // non-boxed, the walk MUST stop at this group (the non-boxed var has no opposite bound).
            let all_boxed = breakpoints[idx..group_end]
                .iter()
                .all(|&(j, _, _)| self.boxed_flip_side(j).is_some());

            // The additional primal motion flipping the WHOLE group would absorb.
            let group_absorb: f64 = breakpoints[idx..group_end]
                .iter()
                .map(|&(j, _, ap)| ap * self.box_width(j))
                .sum();

            if !all_boxed || absorbed + group_absorb >= total_delta {
                // Stop here: the largest-|α| member of this group is the entering variable.
                entering = Some(best_j);
                break;
            }

            // Flip the whole group and keep extending the step.
            for &(j, _, _) in &breakpoints[idx..group_end] {
                if let Some(new_at) = self.boxed_flip_side(j) {
                    flips.push((j, new_at));
                    absorbed += alpha[j].abs() * self.box_width(j);
                }
            }
            idx = group_end;
        }

        // 4. If the walk consumed every breakpoint without covering `total_delta`, the last group is the
        //    entering group (the long step reaches as far as the flips allow): its largest-|α| member
        //    enters and is removed from the speculative flip set. `breakpoints` is non-empty here (the
        //    empty case returned `None` above), so `last()` always yields.
        if let (None, Some(&(last_j, last_ratio, _))) = (entering, breakpoints.last()) {
            let band = feas * (1.0 + last_ratio);
            let start = breakpoints
                .iter()
                .position(|bp| bp.1 >= last_ratio - band)
                .unwrap_or(0);
            let best_j = breakpoints[start..]
                .iter()
                .map(|&(j, _, ap)| (j, ap))
                .fold(
                    (last_j, 0.0_f64),
                    |(bj, bp), (j, ap)| {
                        if ap > bp { (j, ap) } else { (bj, bp) }
                    },
                )
                .0;
            flips.retain(|&(j, _)| breakpoints[start..].iter().all(|&(bj, _, _)| bj != j));
            entering = Some(best_j);
        }

        // The entering variable never flips (it enters the basis).
        if let Some(q) = entering {
            flips.retain(|&(j, _)| j != q);
        }

        // **Bit-identity guard.** When no flip was taken, the long step degenerated to a single pivot —
        // the entering choice MUST match the standard smallest-ratio test exactly (same tiebreak, same
        // pivot), or a 0 %-boxed instance (`degen3`/`25fv47`) would silently take a *different* — and
        // possibly non-converging — path. The walk's group/band tiebreak is not guaranteed identical to
        // `dual_consider_entering`'s running-incumbent rule, so defer to the standard pick whenever the
        // flip set is empty. (With flips, the long step legitimately changes the entering variable; that
        // path is validated by the same-optimum gate.)
        if flips.is_empty() {
            let (q, _dir, _t) = self.dual_ratio_test(leave_at, delta_p, alpha, d)?;
            return Some((q, Vec::new()));
        }

        Some((
            entering.expect("non-empty breakpoints yield an entering var"),
            flips,
        ))
    }

    /// **#140.** The opposite-bound side variable `k` would flip to in a BFRT long step, or `None` if it
    /// is **not boxed** (no finite opposite bound to flip to: free, one-sided, or fixed). A boxed
    /// nonbasic at its lower bound flips to upper and vice versa; the flip changes its primal value by
    /// `±(hi − lo)` while it stays nonbasic.
    fn boxed_flip_side(&self, k: usize) -> Option<NonbasicAt> {
        if !(self.lo[k].is_finite() && self.hi[k].is_finite() && self.lo[k] < self.hi[k]) {
            return None; // not boxed — cannot flip
        }
        match self.status[k] {
            VarStatus::Nonbasic(NonbasicAt::Lower) => Some(NonbasicAt::Upper),
            VarStatus::Nonbasic(NonbasicAt::Upper) => Some(NonbasicAt::Lower),
            _ => None, // a free `Zero` seat or a basic var never flips in BFRT
        }
    }

    /// **#140.** The box width `hi − lo` of variable `k` (`0` if not finitely boxed). The primal motion
    /// a single bound flip of `k` injects into the leaving row is `α_pk · width`.
    fn box_width(&self, k: usize) -> f64 {
        if self.lo[k].is_finite() && self.hi[k].is_finite() {
            (self.hi[k] - self.lo[k]).max(0.0)
        } else {
            0.0
        }
    }

    /// **#140.** Apply a BFRT flip set: move each boxed nonbasic `(j, new_at)` to its opposite bound and
    /// fold the resulting primal-value changes into `x_B` through **one** aggregated FTRAN. A flip is a
    /// primal-value change on a variable that stays **nonbasic**, so the basis matrix `B` is unchanged
    /// (no factor update, no eta) — the only work is `col_BFRT = B⁻¹·Σⱼ(Δxⱼ·aⱼ)` and `x_B −= col_BFRT`.
    /// The maintained reduced costs `d̄` are **not** touched: they depend on `y = B⁻ᵀc_B`, which a flip
    /// does not change. HiGHS's `updateFlip` + single `updateFtranBFRT` (`k` flips → one solve).
    ///
    /// Returns `false` if any flip would target a non-finite bound (a guard that should never fire —
    /// `dual_ratio_test_bfrt` only emits flips for finitely-boxed vars — so the caller treats it as a
    /// drift signal and falls back to a single pivot); `true` on a clean apply.
    fn apply_bound_flips(&mut self, flips: &[(usize, NonbasicAt)]) -> bool {
        if flips.is_empty() {
            return true;
        }
        // Aggregate Σⱼ Δxⱼ·aⱼ into one RHS, where Δxⱼ = value(new_at) − x[j].
        let mut rhs = vec![0.0; self.m];
        let mut deltas: Vec<(usize, NonbasicAt, f64)> = Vec::with_capacity(flips.len());
        for &(j, new_at) in flips {
            let new_val = self.nonbasic_value(j, new_at);
            if !new_val.is_finite() {
                return false; // guard: never flip onto an infinite bound
            }
            let dx = new_val - self.x[j];
            if dx == 0.0 {
                continue; // already on that side (degenerate) — nothing to inject
            }
            for &(row, val) in &self.cols[j] {
                rhs[row] += val * dx;
            }
            deltas.push((j, new_at, new_val));
        }
        if deltas.is_empty() {
            return true;
        }
        // One FTRAN: col_BFRT = B⁻¹·rhs, then x_B −= col_BFRT (the basic values absorb the flips).
        let mut col_bfrt = vec![0.0; self.m];
        self.basis_fact.ftran(&rhs, &mut col_bfrt);
        for (i, &c) in col_bfrt.iter().enumerate() {
            self.x[self.basis[i]] -= c;
        }
        // Commit the nonbasic flips (value + side) now that x_B reflects them.
        for &(j, new_at, new_val) in &deltas {
            self.status[j] = VarStatus::Nonbasic(new_at);
            self.x[j] = new_val;
        }
        true
    }

    /// Feed the pricing rule the pivot it just took. For a basis change (`leaving` is `Some((row,
    /// var))`), a Devex-style rule also needs the **pivot row** `ρ = e_rᵀ B⁻¹` (`α_j = ρᵀ a_j`),
    /// which costs one extra BTRAN — computed only when the rule asks ([`Pricing::needs_pivot_row`]).
    /// On a bound flip (`leaving` is `None`) there is no basis change and nothing to update.
    fn notify_pricer(&mut self, entering: usize, leaving: Option<(usize, usize)>, col: &[f64]) {
        let Some((row, leaving_var)) = leaving else {
            return;
        };
        let pivot = col[row];
        if self.pricer.needs_pivot_row() {
            // Compute the pivot row into the reusable `alpha_buf`; take it out so the `&mut self`
            // `on_pivot` call doesn't alias it, then restore (a Vec move each way, zero-copy).
            let mut alpha = std::mem::take(&mut self.alpha_buf);
            self.compute_pivot_row(row, &mut alpha);
            let info = PivotInfo {
                entering,
                leaving: Some(leaving_var),
                pivot,
                pivot_row: &alpha,
            };
            self.pricer.on_pivot(&info);
            self.alpha_buf = alpha;
        } else {
            let info = PivotInfo {
                entering,
                leaving: Some(leaving_var),
                pivot,
                pivot_row: &[],
            };
            self.pricer.on_pivot(&info);
        }
    }

    /// Compute the Devex pivot row `α_j = ρᵀ a_j` (with `ρ = e_rᵀ B⁻¹`) into `alpha` (length `ntot`).
    ///
    /// The BTRAN of the unit RHS `e_row` is a **trivially sparse** solve, so it goes through the
    /// hyper-sparse [`btran_sparse`](Basis::btran_sparse): on the large LPs `ρ` comes back 98–99 %
    /// zeros (`80bau3b`/`greenbea`), and the entry's own density switch falls back to a dense sweep
    /// when `ρ` is dense (`25fv47`).
    ///
    /// **Phase 2 (this path, hyper-sparsity · milestone-4-scope):** with the [`RowView`] the
    /// projection is fully sparse — gather `ρ`'s support against the matching CSR rows into
    /// rank-keyed `(j, ρ_r·a_rj)` products, sort, and sum each column's run, touching only
    /// `O(T log T)` work for `T = Σ |row_r|, r ∈ supp ρ` instead of sweeping all of `[A | −I]`.
    /// The rank keys make every `α_j` sum in the dense sweep's exact storage order — for any
    /// column ordering — and the `ρ[r] ≠ 0` skip is preserved, so the result is **bit-identical**
    /// (the debug gate below asserts it per pivot). When ρ's support is too dense for the sort to
    /// pay (the [`DENSITY_DEN`] switch; `25fv47`), the phase-1 guarded column sweep runs instead
    /// — same bits either way. `α` is zeroed in `O(touched)` from the previous scatter's record.
    fn compute_pivot_row(&mut self, row: usize, alpha: &mut [f64]) {
        // BTRAN solves Bᵀ ρ = e_row — a single-nonzero (hyper-sparse) RHS — leaving ρ in `rho_buf`.
        self.btran_leaving_row(row);
        self.project_pivot_row(alpha);
    }

    /// BTRAN the leaving row's unit RHS `e_row` into `rho_buf` (`ρ = B⁻ᵀe_row`, the pivotal row of
    /// `B⁻¹`) and return the **exact** DSE weight `ρᵀρ = ‖B⁻ᵀe_row‖²`. This is the cheap half of
    /// [`compute_pivot_row`](Self::compute_pivot_row) — used on its own by the CHUZR write-back-on-select
    /// validation, which needs the exact weight of a *candidate* leaving row without the (more
    /// expensive) full pivot-row projection. The accepted candidate reuses the `ρ` left in `rho_buf`
    /// for [`project_pivot_row`](Self::project_pivot_row), so no BTRAN is repeated.
    fn btran_leaving_row(&mut self, row: usize) -> f64 {
        self.e_buf.clear();
        self.e_buf.push(row, 1.0);
        self.basis_fact.btran_sparse(&self.e_buf, &mut self.rho_buf);
        let rho = &self.rho_buf.values;
        let mut rho_sq = 0.0;
        for &i in &self.rho_buf.index {
            let r = rho[i as usize];
            rho_sq += r * r;
        }
        rho_sq
    }

    /// Project the pivotal row `α_j = ρᵀ a_j` for the `ρ` currently in `rho_buf` (from a prior
    /// [`btran_leaving_row`](Self::btran_leaving_row)) into `alpha`. The expensive half of the pivot row.
    fn project_pivot_row(&mut self, alpha: &mut [f64]) {
        let rho = &self.rho_buf.values;
        let sparse_rho = self.rho_buf.index.len() * DENSITY_DEN <= self.m;
        match &self.row_view {
            Some(view) if sparse_rho => {
                // Restore alpha's all-zero-off-support invariant: clear only what the previous
                // scatter wrote — or everything, once, if a dense sweep last filled it.
                if self.alpha_dense {
                    alpha.fill(0.0);
                    self.alpha_dense = false;
                } else {
                    for &j in &self.alpha_touched {
                        alpha[j as usize] = 0.0;
                    }
                }
                self.alpha_touched.clear();
                // Gather the touched products, keyed by (column, within-column rank).
                self.scatter_buf.clear();
                for &r in &self.rho_buf.index {
                    let rr = rho[r as usize];
                    if rr == 0.0 {
                        continue; // same skip as the dense sweep's guard (explicit-zero support)
                    }
                    for k in view.ptr[r as usize]..view.ptr[r as usize + 1] {
                        let key = (u64::from(view.col[k]) << RANK_BITS) | u64::from(view.rank[k]);
                        self.scatter_buf.push((key, rr * view.val[k]));
                    }
                }
                // Sort, then sum each column's run in rank (= storage) order — the dense sweep's
                // exact addition sequence. Keys are unique, so the unstable sort is total.
                self.scatter_buf.sort_unstable_by_key(|&(key, _)| key);
                let mut k = 0;
                while k < self.scatter_buf.len() {
                    let j = (self.scatter_buf[k].0 >> RANK_BITS) as usize;
                    let mut s = 0.0;
                    while k < self.scatter_buf.len()
                        && (self.scatter_buf[k].0 >> RANK_BITS) as usize == j
                    {
                        s += self.scatter_buf[k].1;
                        k += 1;
                    }
                    alpha[j] = s;
                    #[allow(clippy::cast_possible_truncation)] // j came from a u32 column index
                    self.alpha_touched.push(j as u32);
                }
            }
            _ => {
                // Phase-1 path (no row-view, or ρ too dense for the scatter to pay): α_j = ρᵀ a_j
                // over the sparse columns of [A | −I], skipping rows where ρ is zero. `ρ.values`
                // is dense (O(1) read) and zero off its support, so the guard drops the dead
                // multiplies. Every entry is overwritten, so the touched record is irrelevant —
                // flag the full write for the next scatter's clear instead.
                for (j, aj) in alpha.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for &(r, v) in &self.cols[j] {
                        let rr = rho[r];
                        if rr != 0.0 {
                            s += rr * v;
                        }
                    }
                    *aj = s;
                }
                self.alpha_touched.clear();
                self.alpha_dense = true;
            }
        }

        // Debug-only bit-stability gate: the scatter must reproduce the dense column sweep
        // exactly (to the bit, including signed zeros) — same playbook as the #15 ColStats gate.
        #[cfg(debug_assertions)]
        for (j, col) in self.cols.iter().enumerate() {
            let mut s = 0.0;
            for &(r, v) in col {
                let rr = rho[r];
                if rr != 0.0 {
                    s += rr * v;
                }
            }
            debug_assert!(
                alpha[j].to_bits() == s.to_bits(),
                "sparse pivot-row projection drifted from the dense sweep at α_{j}: {} vs {}",
                alpha[j],
                s
            );
        }
    }

    // --- Pricing (entering variable) -------------------------------------------------------

    /// Choose the entering variable for objective `cost` and duals `y`. Delegates to the pluggable
    /// [`Pricing`] rule on reduced costs `d_k = cost_k − yᵀ a_k`, except under the **Bland
    /// override**: after many degenerate steps the driver bypasses the rule and takes the
    /// first-eligible index (smallest), which guarantees termination regardless of the pricer
    /// (ratio-test, pricing). Returns the entering variable and direction, or `None` at
    /// optimality for this objective.
    fn price(&mut self, cost: &[f64], y: &[f64]) -> Option<(usize, f64)> {
        let tol = self.opts.optimality_tol;
        let use_bland = self.iters > (self.ntot as u64) * 8 + 200;

        if use_bland {
            // Bland: first eligible nonbasic by index. Overrides the pricing rule for termination.
            for k in 0..self.ntot {
                let VarStatus::Nonbasic(at) = self.status[k] else {
                    continue;
                };
                let d = self.reduced_cost(k, cost, y);
                let dir = match at {
                    NonbasicAt::Lower if d < -tol => 1.0,
                    NonbasicAt::Upper if d > tol => -1.0,
                    NonbasicAt::Zero if d < -tol => 1.0,
                    NonbasicAt::Zero if d > tol => -1.0,
                    _ => continue,
                };
                return Some((k, dir));
            }
            return None;
        }

        // Fill the pricer's view: reduced cost per variable + a nonbasic-status projection.
        for k in 0..self.ntot {
            match self.status[k] {
                VarStatus::Nonbasic(at) => {
                    self.reduced_buf[k] = self.reduced_cost(k, cost, y);
                    self.status_view[k] = Some(at.into());
                }
                VarStatus::Basic => self.status_view[k] = None,
            }
        }
        let view = PriceView {
            status: &self.status_view,
            reduced_cost: &self.reduced_buf,
            tol,
        };
        self.pricer.select(&view)
    }

    /// Reduced cost `d_k = cost_k − yᵀ a_k`.
    fn reduced_cost(&self, k: usize, cost: &[f64], y: &[f64]) -> f64 {
        let mut d = cost[k];
        for &(row, val) in &self.cols[k] {
            d -= y[row] * val;
        }
        d
    }

    // --- Ratio test (leaving variable) -----------------------------------------------------

    /// Bounded-variable primal ratio test for phase 2 — chooses the step length and the leaving
    /// variable through the pluggable [`RatioTest`] seam (ADR 0002, ratio-test). Determines how far
    /// the entering variable `q` can move in direction `dir` before a basic variable hits a bound or
    /// `q` reaches its own opposite bound (a bound flip).
    ///
    /// The driver projects its per-*variable* state onto per-*row* slices (`basic_value/lower/upper`
    /// indexed by basis row) into reused scratch, builds a [`RatioView`], and lets the strategy pick
    /// the leave. The default [`Standard`] rule is the exact min-ratio test with a largest-pivot
    /// tiebreak; either way the choice never changes the optimum (any valid blocking row is a legal
    /// leave, correctness REQ-CORRECT-05). The driver then snaps the leaving variable exactly onto
    /// its bound in [`apply_step`](Self::apply_step).
    fn primal_ratio_test(&mut self, q: usize, dir: f64, col: &[f64]) -> RatioOutcome {
        // Project the basic variables' values and boxes onto per-row scratch slices the strategy
        // indexes by basis row (the driver's `x`/`lo`/`hi` are per variable).
        for i in 0..self.m {
            let b = self.basis[i];
            self.basic_value_buf[i] = self.x[b];
            self.basic_lower_buf[i] = self.lo[b];
            self.basic_upper_buf[i] = self.hi[b];
        }
        let view = RatioView {
            col,
            basic_value: &self.basic_value_buf,
            basic_lower: &self.basic_lower_buf,
            basic_upper: &self.basic_upper_buf,
            dir,
            entering_flip: self.entering_bound_flip(q, dir),
            feas_tol: self.opts.feasibility_tol,
        };
        match self.ratio.choose(&view) {
            ratio_test::RatioOutcome::Unbounded => RatioOutcome::Unbounded,
            ratio_test::RatioOutcome::Step { t, leave } => RatioOutcome::Step {
                t,
                leave: leave.map(|(row, pivot, at)| (row, pivot, NonbasicAt::from(at))),
            },
        }
    }

    /// The step at which the entering variable would hit its *opposite* bound (a bound flip).
    /// `+∞` when that bound is infinite.
    fn entering_bound_flip(&self, q: usize, dir: f64) -> f64 {
        if dir > 0.0 {
            if self.hi[q].is_finite() {
                self.hi[q] - self.x[q]
            } else {
                f64::INFINITY
            }
        } else if self.lo[q].is_finite() {
            self.x[q] - self.lo[q]
        } else {
            f64::INFINITY
        }
    }

    // --- Pivot application -----------------------------------------------------------------

    /// Apply a step of length `t` in direction `dir` for entering variable `q`. If `leave` is
    /// `None`, the entering variable performed a bound flip (no basis change). Otherwise the basic
    /// variable in row `leave.0` leaves to bound `leave.2` and `q` enters the basis there.
    ///
    /// Returns false only on a non-progressing degenerate situation that the caller treats as done.
    fn apply_step(
        &mut self,
        q: usize,
        dir: f64,
        t: f64,
        col: &[f64],
        leave: Option<(usize, f64, NonbasicAt)>,
    ) -> bool {
        // Update primal values: entering moves by dir*t, each basic by −dir*col[i]*t.
        if t != 0.0 {
            self.x[q] += dir * t;
            for (i, &ci) in col.iter().enumerate() {
                self.x[self.basis[i]] -= dir * ci * t;
            }
        }

        match leave {
            None => {
                // Bound flip: q stays nonbasic but switches bound side.
                let new_at = if dir > 0.0 {
                    NonbasicAt::Upper
                } else {
                    NonbasicAt::Lower
                };
                self.x[q] = self.nonbasic_value(q, new_at);
                self.status[q] = VarStatus::Nonbasic(new_at);
                true
            }
            Some((row, _pivot, at)) => {
                let leaving = self.basis[row];
                // Snap the leaving variable exactly onto its bound and mark its status.
                self.x[leaving] = self.nonbasic_value(leaving, at);
                self.status[leaving] = VarStatus::Nonbasic(at);
                // q enters the basis in this row.
                self.basis[row] = q;
                self.status[q] = VarStatus::Basic;
                // Update the factorization with the product-form (eta) update around the pivot
                // (`col` is the pre-pivot FTRAN image `B⁻¹ a_q`, so `col[row]` is the pivot).
                // A singular update or a full eta file triggers a refactorize from the new basis.
                let updated = self.basis_fact.update(row, col, &self.cols[q]);
                if !updated || self.basis_fact.needs_refactorize() {
                    // Eta budget hit or a singular update: count this trigger (diagnostics only),
                    // then rebuild. This is the frequency Forrest–Tomlin cuts.
                    self.eta_budget_refactorizes += 1;
                    self.refactorize_basis();
                    if self.singular_basis {
                        // Singular refactorize (#210): `u_rows` is empty — do NOT call
                        // `recompute_basic_values` (it would FTRAN on a broken factorization).
                        // Return `true` so the pivot is recorded (the loop checks `singular_basis`
                        // at its next iteration and exits with `IterationLimit`).
                        return true;
                    }
                    self.recompute_basic_values();
                } else if self.basis_fact.eta_count()
                    >= self
                        .basis_fact
                        .eta_budget()
                        .saturating_sub(XB_RESYNC_MARGIN)
                        .max(RESIDUAL_CHECK_MIN_ETAS)
                {
                    // Long-chain resync: the incremental `x_B` update accumulates enough round-off
                    // drift in the final `XB_RESYNC_MARGIN` pivots before a forced rebuild to
                    // corrupt the ratio test into a false `Infeasible`/`Unbounded` on an
                    // ill-conditioned, budget-capped solve (#186). Resync every pivot in that
                    // window; count it so a gate can assert the guard demonstrably fired (same
                    // pattern as `residual_refactorizes` for #42).
                    self.xb_resyncs += 1;
                    self.recompute_basic_values();
                } else if self.iters.is_multiple_of(64) {
                    // Periodic resync: cheap common-case path — every 64 pivots on a short chain.
                    self.recompute_basic_values();
                }
                true
            }
        }
    }

    // --- Linear algebra against the basis (through the pluggable factorization) ------------

    /// FTRAN: solve `B d = a_q`, returning `d = B⁻¹ a_q` (the entering column in the basis).
    fn ftran_col(&self, q: usize) -> Vec<f64> {
        let mut a = vec![0.0; self.m];
        for &(row, val) in &self.cols[q] {
            a[row] = val;
        }
        let mut out = vec![0.0; self.m];
        self.basis_fact.ftran(&a, &mut out);
        out
    }

    /// The FTRAN residual `‖B·col − a_q‖∞` for the entering column `q` and its FTRAN image `col`.
    /// Zero in exact arithmetic; it grows as the product-form eta chain accumulates round-off, so it
    /// is the drift signal for a refactorize (lp-numerics, numerical-stability).
    ///
    /// `B·col = Σ_i col[i]·(column of the variable basic in row i)`; subtract `a_q` and take the max
    /// magnitude. Sparse in both the basis columns and `a_q`.
    fn ftran_residual(&self, q: usize, col: &[f64]) -> f64 {
        // Accumulate B·col over the basic columns.
        let mut bx = vec![0.0; self.m];
        for (i, &ci) in col.iter().enumerate() {
            if ci != 0.0 {
                for &(row, val) in &self.cols[self.basis[i]] {
                    bx[row] += val * ci;
                }
            }
        }
        // Subtract a_q (the entering column).
        for &(row, val) in &self.cols[q] {
            bx[row] -= val;
        }
        bx.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    }

    /// If the entering column's FTRAN has drifted past [`REFACTOR_RESIDUAL_TOL`] (checked every
    /// [`RESIDUAL_CHECK_EVERY`] pivots), rebuild the factorization, resync the basic values, and
    /// recompute `col` against the fresh factors. Returns the column to use for the pivot — refreshed
    /// when a refactorize happened, otherwise the original. This is the conditioning-adaptive
    /// refactorize trigger (basis-factorization): it lets the eta chain run long on
    /// well-conditioned bases yet rebuilds early on ill-conditioned ones, before the drift can
    /// mislead the ratio-test into a false unbounded.
    fn refactorize_if_drifted(&mut self, q: usize, col: Vec<f64>) -> Vec<f64> {
        // Skip while the eta chain is too short to have drifted, or off the check cadence.
        if self.basis_fact.eta_count() < RESIDUAL_CHECK_MIN_ETAS
            || !self.iters.is_multiple_of(RESIDUAL_CHECK_EVERY)
        {
            return col;
        }
        if self.ftran_residual(q, &col) <= REFACTOR_RESIDUAL_TOL {
            return col;
        }
        // The drift trigger fired: count it (diagnostics only) before rebuilding.
        self.residual_refactorizes += 1;
        self.refactorize_basis();
        if self.singular_basis {
            // Singular refactorize (#210): return the old column — the loop will see
            // `singular_basis = true` at its next iteration check and exit gracefully with
            // `IterationLimit` before any further LU access on the broken factorization.
            return col;
        }
        self.recompute_basic_values();
        self.ftran_col(q)
    }

    /// BTRAN: solve `Bᵀ y = c_B`, returning the dual vector `y = (B⁻¹)ᵀ c_B`.
    fn btran(&self, cost: &[f64]) -> Vec<f64> {
        // c_B[i] = cost of the variable basic in row i.
        let mut cb = vec![0.0; self.m];
        for (i, cbi) in cb.iter_mut().enumerate() {
            *cbi = cost[self.basis[i]];
        }
        let mut y = vec![0.0; self.m];
        self.basis_fact.btran(&cb, &mut y);
        y
    }

    // --- Finalization ----------------------------------------------------------------------

    /// Package the structural solution and objective in the model's original sense.
    fn finish(mut self, status: Status) -> Solution {
        // #581 τ-tax wall attribution: total nanos in the DSE `τ = B⁻¹ρ` FTRAN. Divide by the solve's
        // `stats.wall_secs` for the τ-FTRAN's fraction of wall (the prize-size the density profile can't
        // give). Printed alongside the `ftran-profile` histogram; compiles out of a default build.
        #[cfg(feature = "ftran-profile")]
        eprintln!("ftran-profile: tau_ftran_nanos={}", self.tau_ftran_nanos);
        #[cfg(feature = "ftran-profile")]
        eprintln!(
            "ftran-profile: validation_btran_nanos={}",
            self.validation_btran_nanos
        );
        // #196 HOOK 2: the DSE weights (row-indexed ‖B⁻ᵀeᵢ‖²) the dual maintained, `Some` only under
        // dual + steepest (`dse_weight` is empty otherwise), and the final basis. Diagnostics only.
        let dse_weights = if self.dse_weight.is_empty() {
            None
        } else {
            Some(self.dse_weight.clone())
        };
        let basic_vars = self.basis.clone();
        match status {
            Status::Optimal => {
                // One clean resync to remove accumulated round-off before reporting.
                self.recompute_basic_values();
                let x: Vec<f64> = self.x[..self.n].to_vec();
                let objective = self.report_objective(&x);
                Solution {
                    status,
                    objective,
                    x,
                    iters: self.iters,
                    residual_refactorizes: self.residual_refactorizes,
                    eta_budget_refactorizes: self.eta_budget_refactorizes,
                    refactorizes: self.refactorizes,
                    lu_fill_peak: self.lu_fill_peak,
                    lu_fill_sum: self.lu_fill_sum,
                    xb_resyncs: self.xb_resyncs,
                    singular_repairs: self.singular_repairs,
                    dse_rechooses: self.dse_rechooses,
                    dse_recomputes: self.dse_recomputes,
                    positive_edge_overrides: self.positive_edge_overrides,
                    #[cfg(feature = "stats")]
                    validation_btran_count: self.validation_btran_count,
                    #[cfg(feature = "stats")]
                    validation_btran_support_sum: self.validation_btran_support_sum,
                    #[cfg(feature = "stats")]
                    validation_btran_sparse_routable: self.validation_btran_sparse_routable,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_calls: self.chuzr_sweep_calls,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_nanos: self.chuzr_sweep_nanos,
                    dual_cycle_breaks: self.dual_cycle_breaks,
                    bound_flips: self.bound_flips,
                    bound_flip_steps: self.bound_flip_steps,
                    farkas_ray: None,
                    phases: self.phases,
                    dse_weights,
                    basic_vars,
                }
            }
            Status::Infeasible | Status::Unbounded | Status::IterationLimit => {
                // On a dual-concluded `Infeasible`, materialize the Farkas ray from the seed — one
                // BTRAN here, nothing per-iteration (`dual-phase-1`). `None` for every other path.
                let farkas_ray = self.farkas_ray_from_seed();
                Solution {
                    status,
                    objective: f64::NAN,
                    x: self.x[..self.n].to_vec(),
                    iters: self.iters,
                    residual_refactorizes: self.residual_refactorizes,
                    eta_budget_refactorizes: self.eta_budget_refactorizes,
                    refactorizes: self.refactorizes,
                    lu_fill_peak: self.lu_fill_peak,
                    lu_fill_sum: self.lu_fill_sum,
                    xb_resyncs: self.xb_resyncs,
                    singular_repairs: self.singular_repairs,
                    dse_rechooses: self.dse_rechooses,
                    dse_recomputes: self.dse_recomputes,
                    positive_edge_overrides: self.positive_edge_overrides,
                    #[cfg(feature = "stats")]
                    validation_btran_count: self.validation_btran_count,
                    #[cfg(feature = "stats")]
                    validation_btran_support_sum: self.validation_btran_support_sum,
                    #[cfg(feature = "stats")]
                    validation_btran_sparse_routable: self.validation_btran_sparse_routable,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_calls: self.chuzr_sweep_calls,
                    #[cfg(feature = "stats")]
                    chuzr_sweep_nanos: self.chuzr_sweep_nanos,
                    dual_cycle_breaks: self.dual_cycle_breaks,
                    bound_flips: self.bound_flips,
                    bound_flip_steps: self.bound_flip_steps,
                    farkas_ray,
                    phases: self.phases,
                    dse_weights,
                    basic_vars,
                }
            }
        }
    }

    /// Reconstruct the Farkas ray `y = sign·B⁻ᵀ e_row` from the [`farkas_seed`](Self::farkas_seed)
    /// recorded when the dual loop declared the primal infeasible — a single unit BTRAN (the same
    /// `ρ` shape the loop forms every iteration), signed. `None` when no seed was set (the primal
    /// driver, or a non-dual conclusion). The ray proves `yᵀA ≤ 0 < yᵀb` ([[lp-duality]]); the caller
    /// validates it with [`farkas_ray_is_valid`].
    fn farkas_ray_from_seed(&self) -> Option<Vec<f64>> {
        let (row, sign) = self.farkas_seed?;
        let mut e = vec![0.0; self.m];
        e[row] = 1.0;
        let mut y = vec![0.0; self.m];
        self.basis_fact.btran(&e, &mut y);
        for yi in &mut y {
            *yi *= sign;
        }
        Some(y)
    }

    /// Objective `cᵀx + c₀` in the model's **original** sense.
    fn report_objective(&self, x: &[f64]) -> f64 {
        let dot: f64 = self.lp.obj.iter().zip(x).map(|(&c, &xj)| c * xj).sum();
        dot + self.lp.obj_offset
    }
}

/// One dual-ratio-test candidate evaluation — shared verbatim by the dense sweep and the #308
/// support walk in [`Solver::dual_ratio_test`], so the two paths cannot drift apart. A free
/// function (not a closure) and `#[inline(always)]`: the dense sweep runs it `ntot` times per
/// pivot, and a non-inlined call there measurably taxed the dense-ρ instances (degen3/25fv47
/// ABBA cluster, ~+2%) for zero benefit.
#[inline(always)]
#[allow(clippy::too_many_arguments)] // the flattened captures of the former closure
fn dual_consider_entering(
    status: &[VarStatus],
    d: &[f64],
    feas: f64,
    s: f64,
    bland: bool,
    j: usize,
    a: f64,
    best: &mut Option<(usize, f64, f64)>,
) {
    let VarStatus::Nonbasic(at) = status[j] else {
        return; // only nonbasic columns can enter
    };
    if a.abs() <= feas {
        return; // a sub-feasibility pivot can't bound the step (near-singular guard)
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
    let dj = d[j];
    // Ratio: how far the dual step can grow before d̄_j hits 0. Clamp tiny negative reduced
    // costs (round-off past the valid sign) to 0 so the ratio stays ≥ 0.
    let ratio = (dj / sa).abs().max(0.0);
    let pivot = a.abs();
    let take = match *best {
        None => true,
        Some((_, best_ratio, best_pivot)) => {
            // Strictly smaller ratio always wins. On a (relative) tie: Bland keeps the
            // lower-index candidate (the incumbent, since `j` ascends) for termination;
            // otherwise prefer the larger pivot for numerical stability.
            ratio < best_ratio - feas * (1.0 + best_ratio)
                || (!bland && ratio <= best_ratio + feas * (1.0 + best_ratio) && pivot > best_pivot)
        }
    };
    if take {
        *best = Some((j, ratio, pivot));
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
    cols: &'a [Vec<(usize, f64)>],
    basis: &'a [usize],
}

impl BasisColumns for BasisView<'_> {
    fn len(&self) -> usize {
        self.basis.len()
    }

    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for &(row, val) in &self.cols[self.basis[i]] {
            f(row, val);
        }
    }
}

#[cfg(test)]
mod positive_edge_buffer_tests {
    //! **#577 — `positive_edge_agg` reused-scratch hygiene (the #576/#570 hoist guard).**
    //!
    //! #576 hoisted the per-refresh `vec![0.0; m]` aggregation scratch into a reused owned field
    //! `positive_edge_agg`, cleared (`iter_mut … *v = 0.0`) and refilled each refresh instead of
    //! reallocated. Its correctness is the invariant that **`positive_edge_refresh`'s output depends only
    //! on the basis + reduced costs at refresh time, never on what the scratch held from a prior
    //! refresh** — a correct clear makes the incoming buffer content irrelevant. An end-to-end
    //! same-optimum test does **not** catch a broken clear (proven by mutation: the buffer feeds the
    //! compatibility partition → which leaving row CHUZR picks → a *different optimal vertex* but the
    //! *same objective*, REQ-CORRECT-05). So this guards the invariant at the unit level: build a small
    //! armed `Solver`, run a refresh, **poison** the scratch with garbage, run the refresh again from the
    //! identical basis/costs, and assert the partition + `wDual` are **bit-identical**. With a correct
    //! clear the poison is erased; with a partial/absent clear it leaks into `A_D·ρ` and the second
    //! refresh diverges — exactly the regression this exists to catch. `#[cfg(test)]` so it compiles out
    //! of release entirely (zero production surface — the racing-solver instrumentation bar).

    use super::*;

    /// A tiny dual-feasible-ish LP (2 rows, 3 structural cols) — enough that the dual-degenerate set `D`
    /// is non-empty after we pin reduced costs, so the refresh does real aggregation + FTRAN.
    fn tiny_lp() -> Lp {
        // min x0+x1+x2  s.t.  x0+x1 ≤ 4 ,  x1+x2 ≤ 3 ,  x ≥ 0  (CSC: col j → its row entries).
        Lp {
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
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["c0".into(), "c1".into()],
        }
    }

    /// Build an armed (dual + positive-edge) `Solver` with a factorized all-logical basis, and pin the
    /// structural reduced costs into the dual-degenerate band so `D` is non-empty (the refresh aggregates
    /// them). Returns a solver on which `positive_edge_refresh()` does real work.
    fn armed_solver_at_refreshable_state(lp: &Lp) -> Solver<'_, SparseLu, Devex, Standard> {
        let opts = Box::leak(Box::new(Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual_positive_edge: true,
            dual_positive_edge_psi: Some(0.5),
            presolve: PresolveMode::Off,
            ..Options::default()
        }));
        let mut s = Solver::new(
            lp,
            opts,
            SparseLu::new(lp.num_rows()),
            Devex::new(),
            Standard,
        );
        // Factorize the all-logical B = −I (never singular) so the refresh's FTRAN is valid.
        s.refactorize_basis();
        assert!(!s.singular_basis, "all-logical basis must be nonsingular");
        // Put the structural columns into the dual-degenerate set D = {nonbasic j : |d̄_j| ≤ eps}: they
        // are already Nonbasic(Lower) from `new`; pin their reduced cost to exactly 0 so they qualify.
        for j in 0..lp.num_cols() {
            s.dual_d[j] = 0.0;
        }
        s
    }

    /// **The guard.** A refresh after the scratch has been poisoned must produce the **bit-identical**
    /// partition + `wDual` as a refresh from a clean scratch — proving `positive_edge_refresh` fully
    /// clears the reused buffer (the #576 invariant). A broken clear lets the poison leak into `A_D·ρ`
    /// and the second result diverges; this test then fails (verified by mutation: skipping the clear
    /// turns it red).
    #[test]
    fn refresh_is_invariant_to_poisoned_agg_scratch() {
        let lp = tiny_lp();
        let mut s = armed_solver_at_refreshable_state(&lp);

        // Clean refresh → reference partition + wDual.
        s.positive_edge_refresh();
        let ref_compatible = s.positive_edge_compatible.clone();
        let ref_w = s.positive_edge_w.clone();

        // Sanity: the refresh did real work — D non-empty means wDual is not the trivial zero vector, so
        // this test is not vacuous (a no-op refresh would make the invariant trivially hold).
        assert!(
            ref_w.iter().any(|v| *v != 0.0),
            "refresh produced an all-zero wDual — D was empty, the test would be vacuous; \
             adjust the fixture so the dual-degenerate set is non-empty"
        );

        // Poison the reused scratch with garbage that a correct clear MUST erase.
        s.positive_edge_agg.iter_mut().for_each(|v| *v = 1e9);

        // Refresh again from the identical basis + costs. Output must be bit-identical to the clean run.
        s.positive_edge_refresh();
        assert_eq!(
            s.positive_edge_compatible, ref_compatible,
            "positive_edge_refresh leaked stale scratch state into the compatibility partition — the \
             reused `positive_edge_agg` buffer (#576) is not fully cleared each refresh"
        );
        assert_eq!(
            s.positive_edge_w, ref_w,
            "positive_edge_refresh leaked stale scratch state into wDual — the reused `positive_edge_agg` \
             buffer (#576) is not fully cleared each refresh"
        );
    }
}
