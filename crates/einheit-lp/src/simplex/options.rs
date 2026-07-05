//! Solve **configuration types** for the simplex driver: the pluggable-strategy selectors
//! ([`Driver`], [`EdgeWeightMode`], [`DualPhase1`], [`PresolveMode`]) and the [`Options`] tunables
//! struct with its carry defaults.
//!
//! These are the public API surface a caller composes a solve from (ADR 0002 — every strategy is
//! selected here, not hard-wired). The driver loop itself lives in the sibling modules of
//! [`super`]; this module is pure configuration with no solve logic.

// The rustdoc intra-doc links in this module's doc comments (`[`SparseLu`]`, `[`Devex`]`,
// `[`Standard`]`, `[`DefaultPresolve`]`, the `solve*` entry points) resolve against the parent
// module's scope; `super::*` brings those names in for link resolution. The struct/enum
// definitions here have no *runtime* dependency on `super` (the `Default` impl uses only literals),
// so the import is link-resolution-only — hence the `allow`.
#[allow(unused_imports)]
use super::*;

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

/// How aggressively [`DualPhase1::BoundFlip`] abandons its post-handoff true-bounds dual loop to the
/// cost-shifting fallback (#721/#781) — an ADR 0002 pluggable policy selected on [`Options`], the dual
/// analogue of [`EdgeWeightMode`] / [`DualPhase1`]. It governs **only** the early-abandon window (the
/// budget at which a degenerate-grinding bound-flip post-handoff loop hands off to the robust
/// cost-shift phase 1); it changes **no** answer the loop converges to, only how long it grinds a
/// non-converging degenerate root before switching strategy. **Ignored** unless `dual_phase1 ==
/// BoundFlip`, by the primal driver, and by a warm-started dual root (no phase 1 runs).
///
/// The window is `max(ntot, floor)`: the `ntot` term keeps the budget proportional so a genuinely
/// large instance with many *converging* post-handoff pivots is never abandoned; the `floor` is the
/// small-instance backstop. The two variants differ **only** in that floor.
///
/// **Byte-identity (#781).** On the broad-9 (`Flats`) every bound-flip post-handoff loop *converges*
/// well below either window — the measured max is `greenbea` at 3322 post-handoff iters, and the only
/// instance whose post-handoff count exceeds its own `ntot` is `25fv47` (2833 > 2392). So any floor
/// above ~3322 leaves every `Flats` solve abandoning *never* under either variant → the #563
/// behaviour fingerprint is identical. [`Adaptive`](Phase1Strategy::Adaptive)'s `5000` clears that bar
/// with ~1.5× margin; only the degenerate roots (which grind *past* both windows) abandon, and they
/// abandon *earlier* under `Adaptive`, cutting the wasted bound-flip pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Phase1Strategy {
    /// **The pre-#807 carry behaviour (#721), now opt-in.** Abandon window
    /// `max(ntot, HANDOFF_ABANDON_FLOOR=20000)` — set far above any healthy post-handoff envelope so a
    /// converging bound-flip run is *never* abandoned; only an unbounded degenerate grind (assignment /
    /// QAP roots) trips it. No longer the compiled default (see [`Adaptive`](Phase1Strategy::Adaptive)),
    /// but kept selectable via `--phase1-strategy conservative` so the wide window stays available.
    Conservative,
    /// **The default (#807).** Abandon window `max(ntot, ADAPTIVE_ABANDON_FLOOR=5000)` — the same
    /// shape with a tighter small-instance floor. Every `Flats` post-handoff loop still converges
    /// below the window (max 3322, byte-identical, §type docs), so the broad-9 carry is untouched; but
    /// a small-`ntot` degenerate root (`csched007` `ntot` 2109, `qap10` 5970) hands off to cost-shift
    /// *sooner* (window 5000 / 5970 vs 20000), recovering the tail of the wasted-pass time. Promoted to
    /// the default on the #807 Sprint cross-section ABBA (within-run B/A wall SGM 0.8556 — 14.4%
    /// faster, the win entirely csched007 at 2.26×, every other member byte-identical, all
    /// same-optimum). Began life as the #781 opt-in lever (ADR 0002).
    #[default]
    Adaptive,
}

impl Phase1Strategy {
    /// The bound-flip post-handoff early-abandon window for a model with `ntot` total variables — the
    /// number of post-handoff dual iterations the true-bounds loop may grind before abandoning to the
    /// cost-shift fallback. `max(ntot, floor)`: the `ntot` term protects a genuinely large *converging*
    /// instance; the per-variant `floor` is the small-instance backstop (see the type docs). Pure
    /// policy — no solve state, no allocation.
    pub(crate) fn abandon_window(self, ntot: usize) -> u64 {
        let floor = match self {
            Phase1Strategy::Conservative => HANDOFF_ABANDON_FLOOR,
            Phase1Strategy::Adaptive => ADAPTIVE_ABANDON_FLOOR,
        };
        (ntot as u64).max(floor)
    }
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
    /// How aggressively [`DualPhase1::BoundFlip`] abandons a degenerate-grinding post-handoff loop to
    /// the cost-shift fallback (#721/#781/#807). Defaults to [`Phase1Strategy::Adaptive`]
    /// (`max(ntot, 5000)` window — promoted to the default on the #807 Sprint cross-section ABBA, a
    /// 14.4% wall win driven by csched007 at zero Flats cost); [`Phase1Strategy::Conservative`]
    /// (`max(ntot, 20000)`) is the pre-#807 carry behaviour, still selectable. **Ignored** unless
    /// `dual_phase1 == BoundFlip`, by the primal driver, and by a warm-started dual root. The
    /// [`bound_flip_abandon_floor`](Options::bound_flip_abandon_floor) test seam, when `Some`,
    /// overrides this policy with an exact window (below).
    pub phase1_strategy: Phase1Strategy,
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
    /// **#721 bound-flip post-handoff early-abandon window override** (test seam, same shape as
    /// `dual_bland_iters`). `None` (the default) defers to the
    /// [`phase1_strategy`](Options::phase1_strategy) policy window (`max(ntot, floor)`, the default
    /// `Adaptive` floor `5000`) — the budget at which the BoundFlip post-handoff dual loop abandons to
    /// the cost-shift fallback, set above the broad-9's healthy envelope so it never trips on a Flats
    /// solve (which stays byte-identical to the wider `Conservative` window).
    /// `Some(n)` sets the window to **exactly `n`** (NOT `max(ntot, n)`): a correctness gate needs
    /// to trip the budget on a *tiny* degenerate LP whose post-handoff loop grinds only a few dozen iters
    /// — far below its own `ntot` — so the override must set the window *below* `ntot`, which `max(ntot, n)`
    /// could never do. With `max_iters` left high (`c < max_iters`), the *internal* abandon — not a genuine
    /// cap — fires, exercising the cost-shift fallback on a small instance (the production window makes that
    /// unreachable). `Some(n)` is test-only (no CLI flag); production solves leave it `None`, so the carry
    /// is unchanged.
    pub bound_flip_abandon_floor: Option<u64>,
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
    /// **Default `true`** (promoted to the compiled default 2026-06-19, #16, alongside the dual+DSE
    /// driver itself — this doc comment previously read `false`, the pre-promotion state).
    /// Ignored under Dantzig and the primal driver. `dse-weight-refresh` (the #25 HiGHS trace).
    pub dual_dse_smart_refresh: bool,
    /// **#844 sustain — trust the Forrest–Goldfarb recurrence across refactorizes** (the HiGHS
    /// schedule: exact weights at init only, the rank-1 sweep every pivot, no exact recompute
    /// mid-solve). When `true`, the [`dual_dse_smart_refresh`](Self::dual_dse_smart_refresh)
    /// schedule is reshaped: the layer-3 refactorize-tied recompute and the periodic floor are
    /// **disabled** (only the divergence>9 trigger remains, as the safety net), and the sweep is
    /// **never skipped** on a refactorized pivot — a drift rebuild re-forms `τ` against the fresh
    /// factor (one FTRAN; `ρ` is still basis-valid pre-pivot), and a post-pivot eta-budget /
    /// FT-rejection rebuild sweeps with the healthy pre-rebuild values (those rebuilds are
    /// representational, not an accuracy diagnosis of the factor that produced `col`/`τ`).
    /// Write-back-on-select and the accept-reject bar are untouched — pricing quality stays
    /// per-selection exact, so rot can cost re-choices, never iteration quality. **Default `true`**
    /// (promoted to the compiled default 2026-07-05, #899 — a static `m >= DSE_SUSTAIN_MIN_ROWS`
    /// gate keeps smaller solves on the unreshaped #22/#396 schedule; this doc comment previously
    /// read `false`, the pre-promotion state). Not bit-identical when set (weight FP drift can flip
    /// tie-adjacent pivots — Category-B, same-optimum gated). `dse-sustain-844`.
    pub dual_dse_sustain: bool,
    /// **#682/#758 DSE-constant sweep seam (csched007 storm de-risker).** Override the DSE CHUZR
    /// accept-threshold `DSE_ACCEPT_RATIO` (`0.25`): a cheap edge weight is accepted iff
    /// `cheap ≥ ratio · exact`, else it rotted *too small* (looked over-attractive) and the row is
    /// re-chosen. Lowering is more lenient (fewer re-choices, but accepts more-rotted weights →
    /// possibly worse pivots); raising is stricter. **Default `None`** (use the compiled const →
    /// byte-identical carry). Opt-in measurement seam for the #758 storm sweep; not bit-identical when
    /// set (changes the pivot path). Ignored under Dantzig and the primal driver.
    pub dual_dse_accept_ratio: Option<f64>,
    /// **#682/#758 DSE-constant sweep seam.** Override the DSE divergence recompute trigger
    /// `DSE_DIVERGENCE_RATIO_MAX` (`9.0`): the [`dual_dse_smart_refresh`](Self::dual_dse_smart_refresh)
    /// guard fires an exact whole-vector weight recompute when the worst per-CHUZR cheap/exact ratio
    /// exceeds this. Lowering recomputes more aggressively (fresher weights, fewer downstream
    /// re-choices, but each recompute is an exact `m`-BTRAN pass); raising lets rot accumulate.
    /// **Default `None`** (use the const). Opt-in, not bit-identical when set.
    pub dual_dse_divergence_max: Option<f64>,
    /// **#682/#758 DSE-constant sweep seam.** Override the CHUZR re-choice safety-cap multiple
    /// `DSE_MAX_RECHOOSE_PER_M` (`2`, i.e. cap = `2·m`). Each write-back raises a rejected row's weight
    /// to exact, so the loop terminates in `≤ m` re-choices; the cap is a paranoia backstop that should
    /// not bind. Lowering truncates the correction (accepts a still-rotted row → measured iteration
    /// blow-ups, e.g. `25fv47` cap-10 → 61 570 iters). **Default `None`** (use the const). Opt-in, not
    /// bit-identical when set.
    pub dual_dse_max_rechoose_per_m: Option<u32>,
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
    /// factorization (#103/#672/#682). **Default `false`** — the historical default solved unscaled
    /// even though the whole open-source field scales (HiGHS equilibration, Clp geometric, GLOP).
    /// Scaling shrinks the coefficient-magnitude spread, which *can* cut both the iteration count and
    /// the conditioning — but only where the imbalance is cleanly row×column separable. The #682
    /// **residual-conditioning gate** (see [`crate::scaling::GeometricMean`]) makes the default
    /// [`GeometricMean`](crate::scaling::GeometricMean) fire only when scaling actually delivers a
    /// well-conditioned matrix (residual spread ≤ the bar): on the Sprint cross-section it fires on
    /// csched007 (~4× wall win) and the node-LP members (neutral, same optimum) and **declines**
    /// greenbea/25fv47/scfxm2 (whose spread stays ill-conditioned after scaling — a measured wall
    /// loss/flat), leaving those solves byte-identical to the unscaled carry. When it fires it is
    /// **not bit-identical**: the power-of-two factors add zero round-off, but the rebalanced reduced
    /// costs change the pivot path (a same-optimum path change, REQ-CORRECT-05 — never a wrong
    /// answer; the solution is unscaled on return so the reported `x`/objective are in original
    /// units). Gated off until the Sprint ABBA earns it. The CLI exposes `--scale`/`--no-scale`.
    /// Composes with presolve: the reduced model is scaled, so both run.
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
            // #807: Adaptive (max(ntot, 5000) abandon window) is the default — promoted on the Sprint
            // cross-section ABBA (within-run B/A wall SGM 0.8556, the win entirely csched007's 2.26×,
            // every Flats member byte-identical). Conservative (max(ntot, 20000)) stays selectable.
            phase1_strategy: Phase1Strategy::Adaptive,
            dual_perturb: false,
            dual_bland_iters: None,
            // #721: None = defer to phase1_strategy's policy window (carry floor 20000); a test seam only.
            bound_flip_abandon_floor: None,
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
            dual_dse_sustain: true,
            // #682/#758 DSE-constant sweep seams (csched007 storm de-risker). None ⇒ the compiled
            // const → byte-identical carry; set only by the #758 sweep CLI flags.
            dual_dse_accept_ratio: None,
            dual_dse_divergence_max: None,
            dual_dse_max_rechoose_per_m: None,
            dual_positive_edge: true,
            // Explicit Some(0.5) (not None→const): the verified band the 0.855× broad-9 win was
            // measured at (#561), and the exact value the carry-identity guard (#558) asserts. A psi
            // sweep (#11, deferred) may pin a less-aggressive band as a follow-up optimization.
            dual_positive_edge_psi: Some(0.5),
            presolve: PresolveMode::Auto,
            // #682: the residual-conditioning-gated geometric-mean scaling is ARMED in the carry
            // (default-on) — promoted on a verified Sprint cross-section win (researcher's ON B/A
            // wall SGM 0.8069, 19% faster; the win entirely csched007's ~4× at 6034→2638 iters,
            // same optimum). The gate (`GeometricMean` residual bar 64) fires only where scaling
            // delivers a well-conditioned matrix — csched007 + the node-LP members — and DECLINES
            // the rest (greenbea/25fv47/scfxm2/degen3/…) **byte-identical to the unscaled carry**, so
            // the flip moves no Flats fingerprint (refactor-gate stays green). `--no-scale` is the
            // explicit off-switch. The [[carry-identity guard]] pins this default on.
            scale: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **#781 abandon-window policy.** Pins the floor each [`Phase1Strategy`] applies and the
    /// `max(ntot, floor)` shape — the whole semantic difference between the carry and the lever. A
    /// silent change to either floor (or to the `max` shape) flips a degenerate root's handoff point
    /// and is caught here, independent of any solve.
    #[test]
    fn abandon_window_floors_and_shape() {
        // Small instance (`ntot` below both floors): the floor decides — carry 20000, lever 5000.
        assert_eq!(Phase1Strategy::Conservative.abandon_window(2_109), 20_000); // csched007 ntot
        assert_eq!(Phase1Strategy::Adaptive.abandon_window(2_109), 5_000);
        // 25fv47 (the byte-identity binding case): its post-handoff loop converges at 2833, which must
        // stay *below* the lever window so it never abandons (stays byte-identical to the carry).
        assert!(Phase1Strategy::Adaptive.abandon_window(2_392) > 2_833);
        // Large instance (`ntot` above both floors): the `ntot` term dominates, so the two strategies
        // agree — the lever only ever *lowers* the small-instance floor, never the proportional term.
        assert_eq!(Phase1Strategy::Conservative.abandon_window(30_000), 30_000);
        assert_eq!(Phase1Strategy::Adaptive.abandon_window(30_000), 30_000);
        // sct2 (ntot 8036, between the two floors): the `ntot` term floors the window at 8036 under
        // BOTH strategies — the lever cannot push sct2's wasted pass below its own `ntot` (the #781
        // partial-win case that motivates the ② racing escalation).
        assert_eq!(Phase1Strategy::Conservative.abandon_window(8_036), 20_000);
        assert_eq!(Phase1Strategy::Adaptive.abandon_window(8_036), 8_036);
    }

    /// **Carry-identity pin — pluggability Phase 0 (#843).** ONE exhaustive assertion that every
    /// `Options::default()` field resolves to the *shipped carry* — the dual + DSE + bound-flip +
    /// Adaptive + BFRT + positive-edge arm (#16 / #513 / #582 / #807). It consolidates the scattered
    /// default tripwires (this replaces the #781/#807 `default_strategy_is_adaptive` guard) into a
    /// single pin so a silent flip of *any* default is caught here, independent of any solve.
    ///
    /// The `Options { .. }` **destructure has no `..`**, so *adding a field to `Options` fails to
    /// compile here* — the pin stays exhaustive as the struct evolves (the whole point). This is the
    /// runtime half of the guardrail; when the migration introduces the `LpSolver` types
    /// ([[2026-07-01-solver-pluggability-architecture-audit]]), it pairs with a compile-time
    /// `type Carry = …` pin that catches a moved *strategy identity*, while this catches moved
    /// *Config values*.
    #[test]
    fn carry_identity_is_pinned() {
        let Options {
            feasibility_tol,
            optimality_tol,
            max_iters,
            time_limit,
            driver,
            edge_weight,
            dual_phase1,
            phase1_strategy,
            dual_perturb,
            dual_bland_iters,
            bound_flip_abandon_floor,
            bound_flip_ratio,
            u_back_colscatter,
            dual_pivot_growth,
            dual_dse_recompute_interval,
            dual_dse_smart_refresh,
            dual_dse_sustain,
            dual_dse_accept_ratio,
            dual_dse_divergence_max,
            dual_dse_max_rechoose_per_m,
            dual_positive_edge,
            dual_positive_edge_psi,
            presolve,
            scale,
        } = Options::default();

        // Numerics + resource caps.
        assert_eq!(feasibility_tol, 1e-7);
        assert_eq!(optimality_tol, 1e-7);
        assert_eq!(max_iters, 1_000_000);
        assert_eq!(time_limit, None);
        // Coarse structural selectors — the dual+DSE+bound-flip+Adaptive carry (#16 / #807).
        assert_eq!(driver, Driver::Dual);
        assert_eq!(edge_weight, EdgeWeightMode::DualSteepestEdge);
        assert_eq!(dual_phase1, DualPhase1::BoundFlip);
        assert_eq!(phase1_strategy, Phase1Strategy::Adaptive);
        // Dual phase-2 policy levers — the shipped arm.
        assert!(!dual_perturb);
        assert_eq!(dual_bland_iters, None); // production leaves the test seam off
        assert_eq!(bound_flip_abandon_floor, None); // production leaves the test seam off
        assert!(bound_flip_ratio); // #140/#582 BFRT armed
        assert!(!u_back_colscatter); // #663 opt-in, off
        assert_eq!(dual_pivot_growth, None);
        // DSE tuning seams — `None` = the compiled const (production stays compile-time).
        assert_eq!(dual_dse_recompute_interval, None);
        assert!(dual_dse_smart_refresh); // #396 cheaper-#22 armed
        assert!(dual_dse_sustain); // #844 sustain promoted to the carry (verified Sprint ABBA v2 ON 0.9202)
        assert_eq!(dual_dse_accept_ratio, None);
        assert_eq!(dual_dse_divergence_max, None);
        assert_eq!(dual_dse_max_rechoose_per_m, None);
        // #513 dual positive edge — armed at the verified psi.
        assert!(dual_positive_edge);
        assert_eq!(dual_positive_edge_psi, Some(0.5));
        // Preprocessing.
        assert_eq!(presolve, PresolveMode::Auto);
        assert!(scale); // #682: residual-gated scaling armed in the carry (default-on, verified)

        // The enum's own `Default` must agree with the field default (both are the carry).
        assert_eq!(Phase1Strategy::default(), Phase1Strategy::Adaptive);
    }
}
