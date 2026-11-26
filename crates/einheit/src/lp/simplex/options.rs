//! Solve **configuration types** for the simplex driver: the pluggable-strategy selectors
//! ([`Driver`], [`EdgeWeightMode`], [`DualPhase1Mode`], [`PresolveMode`]) and the [`Options`]
//! tunables struct with its defaults.
//!
//! These are the public API surface a caller composes a solve from (ADR 0002 (Pluggable strategies) — every strategy is
//! selected here, not hard-wired). The driver loop itself lives in the sibling modules of
//! [`super`]; this module is pure configuration with no solve logic.
//!
//! **Pluggability Phase 1.** The dual simplex's tuning options used to be ~14 flat fields on the
//! [`Options`] bag (the "ad-hoc flag pile" ADR 0002 (Pluggable strategies)/0007 diagnosed). Phase 1
//! of the pluggability migration relocates each option into the `Config` of the strategy that owns
//! it — the dual steepest-edge pricer ([`DseConfig`]), the dual ratio test ([`DualRatioConfig`]),
//! the positive-edge decorator ([`PositiveEdgeConfig`]) — all aggregated under [`DualConfig`] on
//! [`Options::dual`]; the test-only budgets move to [`DebugSeams`] ([`Options::debug`]). This is
//! **pure data relocation**: dispatch is the run-time selectors on [`Options`], and every config's
//! `Default` is the shipped default setting, so `Options::default()` stays byte-identical to the
//! pre-Phase-1 layout.
// Solve **configuration types** for the simplex driver: the pluggable-strategy selectors
// ([`Driver`], [`EdgeWeightMode`], [`DualPhase1Mode`], [`PresolveMode`]) and the [`Options`] tunables
// struct with its carry defaults.
// **Pluggability Phase 1.** The dual carry's tuning levers used to be ~14 flat fields on the
// [`Options`] bag (the "ad-hoc flag pile" ADR 0002 (Pluggable strategies)/0007 diagnosed). Phase 1 of the pluggability
// migration relocates each lever into the
// `Config` of the strategy that owns it — the dual steepest-edge pricer ([`DseConfig`]), the dual
// ratio test ([`DualRatioConfig`]), the positive-edge decorator ([`PositiveEdgeConfig`]) — all
// aggregated under [`DualConfig`] on [`Options::dual`]; the test-only budgets move to [`DebugSeams`]
// ([`Options::debug`]). This is **pure data relocation**: dispatch is the run-time selectors on
// [`Options`], and every config's `Default` is
// the shipped carry arm, so `Options::default()` stays byte-identical to the pre-Phase-1 carry.

// The rustdoc intra-doc links in this module's doc comments (`[`SparseLu`]`, `[`Devex`]`,
// `[`Standard`]`, `[`DefaultPresolve`]`, the `solve*` entry points) resolve against the parent
// module's scope; `super::*` brings those names in for link resolution. The struct/enum
// definitions here have no *runtime* dependency on `super` (the `Default` impl uses only literals),
// so the import is link-resolution-only — hence the `allow`.
#[allow(unused_imports)]
use super::*;

/// Which simplex driver runs the solve (ADR 0002 (Pluggable strategies) pluggable strategy, selected on [`Options`]).
///
/// The driver is the *loop* — primal drives out dual (reduced-cost) infeasibility from a
/// primal-feasible basis; dual drives out primal (bound) infeasibility from a dual-feasible basis.
/// Both share the same [`Basis`] factorization, hyper-sparse FTRAN/BTRAN, and pivot
/// machinery; only the per-iteration choice of leaving/entering variable differs.
///
/// [`Primal`](Driver::Primal) is the **default** — the dual stays opt-in until it is proven on the hard
/// tier (the milestone). This selector is the load-bearing API the correctness gate and the
/// benchmark harness wire to (`Options { driver: Driver::Dual, .. }` composes with every `solve_with*`
/// entry point for free, no new overloads).
///
/// **This selector has no `Default`, on purpose.** [`Options::default`] is the one place the shipped
/// configuration is written, so there is nothing here to drift from it. The two pins hold it:
/// `carry_identity_is_pinned` holds the `Options` *values*, `carry_composition_pin` holds the
/// component *identity* they resolve to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Driver {
    /// The bounded-variable **primal** simplex — the first driver built, kept as a selectable driver
    /// and a cross-check oracle, and still the dual's post-handoff cleanup path.
    /// **Not** what ships.
    Primal,
    /// The **dual** simplex: keep the basis dual-feasible, drive out primal infeasibility.
    /// Typically needs far fewer iterations than the primal simplex on hard models. **The default**
    /// — [`Options::default`] selects it.
    // The **dual** simplex: keep the basis dual-feasible, drive out primal infeasibility. The
    // factor-2 iteration-count lever on the SGM-dominating instances.
    // **The shipped carry** since — [`Options::default`] selects it.
    Dual,
}

/// A warm child's pricer on the persistent handle ([`Options::reopt_edge_weight`]).
///
/// The default rule (ADR 0093: a warm child inherits its parent's steepest-edge weights) keeps the
/// dual steepest-edge weights across a bound change, so warm children price on the parent's exact
/// norms. On the handle's own basis the persisted weights carry over untouched; on a restored entry
/// — the dive's first child on a fresh handle, or a backtrack — they are re-established exactly for
/// that basis with one recompute before the first pivot, which is what "inherit" means where the
/// handle never saw the parent's solve. On node relaxations the inherited weights need far fewer
/// pivots than a fresh Devex framework.
///
/// A child re-solve is a new solve entered from pivot 0 on the parent's final basis — not the
/// mid-solve switch a reference-framework pricer cannot take — so the child may pick its pricer:
/// `Devex` is the off-switch, ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s arm, which wins where steepest-edge's `τ = B⁻¹ρ` solve
/// is dense on a tall basis *and* Devex's path is no longer (neos-1122047's child, 2.3× cheaper
/// at the same path) and loses everywhere the inherited weights shorten the path.
// The shipped rule is the field's (ADR 0093: a warm child inherits its parent's steepest-edge
// weights): HiGHS keeps its dual steepest-edge weights across a bound change, so its warm
// children price on the parent's exact norms. On the handle's own basis the persisted weights
// carry over untouched; on a restored entry — the dive's first child on a fresh handle, or a
// backtrack — they are re-established exactly for that basis with one recompute before the
// first pivot, which is what "inherit" means where the handle never saw the parent's solve.
// Measured on the fourteen Tempo node seats the inherited weights halve the pivot count of the
// class (turia 1,072 pivots against Devex's 14,230) and read 0.634 against Devex on wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReoptEdgeWeight {
    /// The default: the parent's steepest-edge weights — carried on the handle's own basis,
    /// re-established exactly on a restored entry (ADR 0093 (a warm child inherits its parent's steepest-edge weights)).
    Inherit,
    /// The off-switch: every warm child on a fresh Devex framework (ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s arm; ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)'s
    /// pivot budget rides it).
    Devex,
    /// Devex when the parent's τ density read at or above the dense bar with enough rows to
    /// matter; steepest-edge on the persisted weights otherwise.
    Auto,
}

/// **Which loop solves the dual form** when the dualizer takes it ([`Options::dualize_loop`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualizeLoop {
    /// The dual simplex on the dual form from its slack basis (the arm measured first).
    Dual,
    /// The small-basis child's maintained primal loop from the `z` basis (no phase 1).
    Primal,
}

/// **The ratio test of the primal loops** ([`Options::primal_ratio_test`]): the primal simplex,
/// and the primal that cleans up after the dual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimalRatioTest {
    /// The exact minimum ratio, with the largest pivot among rows tied within a relative `1e-9`.
    Standard,
    /// The Harris two-pass test (Harris 1973): the largest pivot among the rows that block within
    /// the feasibility tolerance of the first.
    Harris,
}

impl PrimalRatioTest {
    /// The rule as a solver takes it.
    pub(crate) fn rule(self) -> Box<dyn crate::lp::ratio_test::RatioTest + Send> {
        match self {
            PrimalRatioTest::Standard => Box::new(crate::lp::ratio_test::Standard),
            PrimalRatioTest::Harris => Box::new(crate::lp::ratio_test::Harris),
        }
    }
}

/// **The form a warm child on the persistent handle is re-solved in** ([`Options::reopt_dual_form`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReoptDualForm {
    /// The default: the child re-solves on the model as given, the dual simplex from the parent's
    /// basis on the inherited pricer (ADR 0093 (a warm child inherits its parent's steepest-edge
    /// weights)).
    Off,
    /// The small-basis child: the child re-solves on the model's **LP dual** — one row per primal
    /// column — from the parent's basis mapped onto that form by complementarity; a primal bound
    /// change is a cost change there, so the child is a primal simplex phase 2 on a basis of `n`
    /// rows. A dive the dual form cannot carry (a bound that turns finite, a statement the map
    /// cannot seat, a dual-form solve that cannot tell infeasible from unbounded) falls back to
    /// the shipped child for that node, observably (`Solution::reopt_form`).
    On,
    /// **The route**: on a model whose LP dual has the smaller basis — more rows than columns —
    /// the dive's first child is **raced** on both forms, interleaved in rounds of equal work
    /// (`Solution::work`, a deterministic count of the elements each arm's solves, PRICE passes
    /// and scans touch: the shipped child's first pivots set the first round's work, each arm then
    /// runs until its own work reaches the round's, the target doubling each round, each arm
    /// re-entering on the basis its round left it at), and the form that concludes first takes
    /// the dive; a wider model takes the shipped child. Neither the boundary nor the exchange rate
    /// is a fitted constant: the boundary is the basis-size law and the exchange rate is each
    /// arm's measured work, and the decision reads counts, never a clock, so the same dive takes
    /// the same form every run.
    Auto,
}

/// Which **dual** leaving-variable (pricing) rule the [`Driver::Dual`] loop uses (ADR 0002 (Pluggable strategies) pluggable
/// strategy, selected on [`Options`]). This is the *dual-side* analogue of the primal
/// [`Pricing`] trait — but DSE is **row-indexed** (a weight per basic
/// variable / per leaving row, `wᵢ ≈ ‖B⁻ᵀeᵢ‖²`), not column-indexed like primal Devex, so it lives on
/// its own seam here rather than through `Pricing`. It has
/// **no effect on the primal driver** — the primal never reads it.
///
/// [`DualSteepestEdge`](EdgeWeightMode::DualSteepestEdge) — choose the leaving row by infeasibility
/// ÷ edge norm — **is the default**. `DualDantzig` remains the DSE oracle.
///
/// **This selector has no `Default`, on purpose.** [`Options::default`] is the one place the shipped
/// configuration is written, so there is nothing here to drift from it. The two pins hold it:
/// `carry_identity_is_pinned` holds the `Options` *values*, `carry_composition_pin` holds the
/// component *identity* they resolve to.
// [`DualSteepestEdge`](EdgeWeightMode::DualSteepestEdge) — the lever, choose the leaving row by
// infeasibility ÷ edge norm — **is the shipped carry**. `DualDantzig` is the spine it beat
// and remains the DSE oracle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeWeightMode {
    /// **Dantzig** leaving rule: pick the most primal-infeasible basic variable (raw `|Δ|`). Cheap per
    /// step, the spine's behavior and the DSE oracle. No per-pivot weight state. The `Default`
    /// baseline (see the type docs); **not** what ships.
    DualDantzig,
    /// **Dual steepest-edge**: pick the leaving row by `Δ² / wᵢ`, where `wᵢ ≈ ‖B⁻ᵀeᵢ‖²` is the
    /// reference edge weight, updated each pivot (Forrest–Goldfarb) and kept honest against an exact
    /// recompute. Fewer dual pivots; one extra FTRAN (`τ = B⁻¹ρ`) per iteration is its whole marginal
    /// cost over Dantzig.
    DualSteepestEdge,
    /// **Dual Devex**: the same `Δ² / wᵢ` selection, but `wᵢ` is a reference-framework weight
    /// maintained by a `max` recurrence over data the pivot already produced — no extra solve of any
    /// kind, and no exact recompute. Accuracy is restored by restarting the framework rather than by
    /// repairing the weights. Default-off; it is the fallback destination a DSE-affordability switch
    /// needs.
    DualDevex,
}

/// How the [`Driver::Dual`] reaches **dual feasibility** from a cold all-logical root (its phase 1).
/// Both land a dual-feasible basis at the **true** costs before the phase-2 spine; they differ in
/// *how*, and that difference is the whole story of the dual handoff cleanup.
///
/// [`CostShift`](DualPhase1Mode::CostShift) is the basic method: shift the wrong-signed nonbasic
/// costs to zero their reduced cost, reach the *shifted* optimum, then unshift and run a primal
/// cleanup. The unshift cascades when a shifted column went basic: a couple of shifts can expose a
/// thousand dual violations and a primal cleanup that dominates the solve.
/// [`BoundFlip`](DualPhase1Mode::BoundFlip) is the structural fix: run the dual simplex itself on a
/// **synthetic-bound subproblem** at the true costs so it reaches dual feasibility with its own
/// feasibility-maintaining pivots — no shift to unwind, no handoff, the cleanup gone structurally.
/// **`BoundFlip` is the default**.
///
/// **This selector has no `Default`, on purpose.** [`Options::default`] is the one place the shipped
/// configuration is written, so there is nothing here to drift from it. The two pins hold it:
/// `carry_identity_is_pinned` holds the `Options` *values*, `carry_composition_pin` holds the
/// component *identity* they resolve to.
// [`CostShift`](DualPhase1Mode::CostShift) is the spine: shift the wrong-signed nonbasic costs to
// zero their reduced cost, reach the *shifted* optimum, then unshift and run a primal cleanup. The
// unshift cascades when a shifted column went basic (greenbea: 2 shifts → 1147 dual violations → an
// 8130-pivot primal cleanup, ~44% of the dual wall). [`BoundFlip`](DualPhase1Mode::BoundFlip) is the
// structural fix: run the dual simplex itself on a **synthetic-bound subproblem** at the true
// costs so it reaches dual feasibility with its own feasibility-maintaining pivots — no shift to
// unwind, no handoff, the cleanup gone structurally. **`BoundFlip` is the shipped carry**.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualPhase1Mode {
    /// **Cost-shifting** phase 1: shift wrong-signed nonbasic reduced costs to zero, then a
    /// post-phase-2 unshift + primal cleanup re-optimizes under the true costs. The `Default`
    /// baseline (see the type docs) and the robust fallback [`BoundFlip`](DualPhase1Mode::BoundFlip)
    /// drops to on a degenerate root; **not** what ships.
    CostShift,
    /// **Bound-flipping** phase 1: replace the primal bounds with a synthetic box per the sign
    /// of each nonbasic cost so the all-logical basis is dual-feasible *for the synthetic problem* at
    /// the true costs, run the phase-2 spine to drive the synthetic primal infeasibility (= the sum of
    /// dual infeasibilities) to zero, then restore the true bounds. No cost shift, no handoff cleanup.
    BoundFlip,
}

/// **Which costs the dual's anti-degeneracy perturbation touches** — a static variant selected
/// on [`DualConfig::perturb_scope`], pluggable per ADR 0002 (Pluggable strategies). Both scopes share the
/// magnitude (`(1 + rand) · (|c| + 1) · base`, the near-optimal gate, the fixed-seed RNG) and
/// the strip; they differ in *which* variables are perturbed and *which way*:
///
/// | | [`Nonbasic`](PerturbScope::Nonbasic) (the default) | [`All`](PerturbScope::All) (the published form) |
/// |---|---|---|
/// | basic variables | untouched (`d̄ = 0` by definition) | perturbed like any other |
/// | direction | toward the **seat** (Lower `+`, Upper `−`, free `Zero` none) | by **bound type**: lower-only `+`, upper-only `−`, boxed toward `sign(c)`, free and fixed none |
/// | logicals | as any nonbasic, at the full base | `(0.5 − rand) · 1e-12` — a tie-breaker, never a sign |
///
/// The default seat-directed rule keeps the perturbed basis dual-feasible by construction, but a
/// column basic at perturbation time carries no record: when it leaves the basis its tie is intact,
/// and stripping the perturbation moves its reduced cost by a random-signed `(B⁻ᵀ p_B)ᵀ a_k` — half
/// of those ties land wrong-signed and need a re-solve at the true costs. The published form — the
/// cost perturbation of the dual simplex as described by Koberstein (2005) and Huangfu & Hall
/// (2018) — perturbs the cost vector regardless of the basis and lets the rebuild's
/// dual-infeasibility correction (flip a boxed nonbasic, shift the rest) restore dual feasibility
/// at the perturbed costs, so every tie the solve will meet is broken. `Default` is `Nonbasic` (see
/// the type docs on [`DualPhase1Mode`]); what ships is [`Options::default`].
// | | [`Nonbasic`](PerturbScope::Nonbasic) (the carry) | [`All`](PerturbScope::All) (the published form) |
// |---|---|---|
// | basic variables | untouched (`d̄ = 0` by definition) | perturbed like any other |
// | direction | toward the **seat** (Lower `+`, Upper `−`, free `Zero` none) | by **bound type**: lower-only `+`, upper-only `−`, boxed toward `sign(c)`, free and fixed none |
// | logicals | as any nonbasic, at the full base | `(0.5 − rand) · 1e-12` — a tie-breaker, never a sign |
//
// The carry's seat-directed rule keeps the perturbed basis dual-feasible by construction, but
// a column basic at perturbation time carries no record: when it leaves the basis its tie is
// intact, and stripping the perturbation moves its reduced cost by a random-signed
// `(B⁻ᵀ p_B)ᵀ a_k` — half of those ties land wrong-signed (dfl001: 70 exposures at the
// bound-flip fallback's 1 812-pivot basis, a 280-pivot re-solve at the true costs). The
// published form — the cost perturbation of the dual simplex as described by Koberstein
// (2005) and Huangfu & Hall (2018) — perturbs the cost vector regardless of the basis and lets
// the rebuild's dual-infeasibility correction (flip a boxed nonbasic, shift the rest) restore
// dual feasibility at the perturbed costs, so every tie the solve will meet is broken. `Default`
// is the carry (see the type docs on [`DualPhase1Mode`]); what ships is [`Options::default`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerturbScope {
    /// Nonbasic variables only, directed by their seat — the default.
    // Nonbasic variables only, directed by their seat — the carry.
    Nonbasic,
    /// Every structural by bound type (basic included, boxed toward `sign(c)`), logicals at a
    /// `1e-12` base — the published form.
    All,
}

/// How aggressively [`DualPhase1Mode::BoundFlip`] abandons its post-handoff true-bounds dual loop to the
/// cost-shifting fallback — an ADR 0002 (Pluggable strategies) pluggable policy selected on [`Options`], the dual
/// analogue of [`EdgeWeightMode`] / [`DualPhase1Mode`]. It governs **only** the early-abandon window (the
/// budget at which a degenerate-grinding bound-flip post-handoff loop hands off to the robust
/// cost-shift phase 1); it changes **no** answer the loop converges to, only how long it grinds a
/// non-converging degenerate root before switching strategy. **Ignored** unless `dual_phase1 ==
/// BoundFlip`, by the primal driver, and by a warm-started dual root (no phase 1 runs).
///
/// The window is `max(ntot, floor)`: the `ntot` term keeps the budget proportional so a genuinely
/// large instance with many *converging* post-handoff pivots is never abandoned; the `floor` is the
/// small-instance backstop. The two variants differ **only** in that floor.
///
/// **Byte-identity.** On healthy models every bound-flip post-handoff loop *converges* well below
/// either window (the measured maximum is about 3.3k post-handoff iterations), so any floor above
/// that leaves every healthy solve abandoning *never* under either variant → the behaviour
/// fingerprint is identical. [`Adaptive`](Phase1Strategy::Adaptive)'s `5000` clears that bar with
/// ~1.5× margin; only the degenerate roots (which grind *past* both windows) abandon, and they
/// abandon *earlier* under `Adaptive`, cutting the wasted bound-flip pass.
// **Byte-identity.** On the broad-9 (`Flats`) every bound-flip post-handoff loop *converges*
// well below either window — the measured max is `greenbea` at 3322 post-handoff iters, and the only
// instance whose post-handoff count exceeds its own `ntot` is `25fv47` (2833 > 2392). So any floor
// above ~3322 leaves every `Flats` solve abandoning *never* under either variant → the
// behaviour fingerprint is identical. [`Adaptive`](Phase1Strategy::Adaptive)'s `5000` clears that bar
// with ~1.5× margin; only the degenerate roots (which grind *past* both windows) abandon, and they
// abandon *earlier* under `Adaptive`, cutting the wasted bound-flip pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Phase1Strategy {
    /// **The earlier behaviour, now opt-in.** Abandon window `max(ntot,
    /// HANDOFF_ABANDON_FLOOR=20000)` — set far above any healthy post-handoff envelope so a
    /// converging bound-flip run is *never* abandoned; only an unbounded degenerate grind
    /// (assignment / QAP roots) trips it. No longer the compiled default (see
    /// [`Adaptive`](Phase1Strategy::Adaptive)), but kept selectable via
    /// `lp.simplex.method.dual.phase1.boundflip.pace = "conservative"` so the wide window stays
    /// available.
    // **The pre-carry behaviour, now opt-in.** Abandon window
    // `max(ntot, HANDOFF_ABANDON_FLOOR=20000)` — set far above any healthy post-handoff envelope so a
    // converging bound-flip run is *never* abandoned; only an unbounded degenerate grind (assignment /
    // QAP roots) trips it. No longer the compiled default (see [`Adaptive`](Phase1Strategy::Adaptive)),
    // but kept selectable via `lp.simplex.method.dual.phase1.boundflip.pace = "conservative"` so the wide window stays available.
    Conservative,
    /// **The default.** Abandon window `max(ntot, ADAPTIVE_ABANDON_FLOOR=5000)` — the same shape
    /// with a tighter small-instance floor. Every healthy post-handoff loop still converges below
    /// the window (byte-identical, §type docs); but a small-`ntot` degenerate root hands off to
    /// cost-shift *sooner* (window 5000 vs 20000), recovering the tail of the wasted-pass time
    /// (ADR 0002 (Pluggable strategies)).
    ///
    /// This one IS the `Default`: `Phase1Strategy::default()` is the bound-flip phase 1's shipped
    /// tuning, and `phase1_strategy_default_is_the_carry` pins the two as equal.
    // **The default.** Abandon window `max(ntot, ADAPTIVE_ABANDON_FLOOR=5000)` — the same
    // shape with a tighter small-instance floor. Every `Flats` post-handoff loop still converges
    // below the window (max 3322, byte-identical, §type docs), so the broad-9 carry is untouched; but
    // a small-`ntot` degenerate root (`csched007` `ntot` 2109, `qap10` 5970) hands off to cost-shift
    // *sooner* (window 5000 / 5970 vs 20000), recovering the tail of the wasted-pass time. Promoted to
    // the default on the Sprint cross-section ABBA (within-run B/A wall SGM 0.8556 — 14.4%
    // faster, the win entirely csched007 at 2.26×, every other member byte-identical, all
    // same-optimum). Began life as the opt-in lever (ADR 0002 (Pluggable strategies)).
    #[default]
    Adaptive,
}

/// Consecutive commitless dual pivot attempts after which the SYNTHETIC bound-flip phase 1
/// abandons. Healthy solves have a high-water stall of **1**, while grinding ones run into the
/// hundreds or thousands; 64 sits far above the first and below the second. A plain constant rather
/// than a fitted bar because the separation is total.
// Consecutive commitless dual pivot attempts after which the SYNTHETIC bound-flip phase 1
// abandons. Measured, not guessed: every healthy Sprint cell's high-water stall is **1** — including
// `degen3` — while the grinders read 101 / 2961 / 3093 / 8577.
// 64 sits 64x above the healthy tail and 1.6x below the lowest grinder. A plain constant rather
// than a fitted bar because the separation is total; a fit is only owed if the ABBA shows cells
// left on the table.
pub(crate) const PHASE1_STALL_CAP: u64 = 64;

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

/// Row threshold for [`PresolveMode::Auto`]: presolve runs when the model has at least this many
/// rows. Below it, presolve costs more than it saves on many models. Revisit when the reduction set
/// changes materially.
// Row threshold for [`PresolveMode::Auto`]: presolve runs when the model has at least this
// many rows. Calibrated against the broad-9: the confirmed non-regressing instances are
// `greenbea` (2 392 rows, 1.53× win) and `80bau3b` (2 262 rows, 0.97× neutral) — both above
// this line. All medium-tier losses (degen3 1 503, ganges 1 309, sctap2 1 090, ship08l 778) and
// the remaining hard instance (25fv47 821) fall below it. `25fv47` is a 1.37× win at this build
// but excluded conservatively — the threshold can be lowered later once degen3/ganges regressions
// close via stronger reductions. Revisit when the reduction set changes materially.
pub const PRESOLVE_AUTO_ROWS_THRESHOLD: usize = 2_000;

/// Whether and how to run [`DefaultPresolve`] before a solve.
///
/// Selected on [`Options::presolve`]. **The default is [`On`](PresolveMode::On)** (ADR
/// ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))). As with the
/// other selectors here, the `Default` impl is the row-gated regime ([`Auto`](PresolveMode::Auto)),
/// not the shipped default: read [`Options::default`] to learn what the binary runs.
// Selected on [`Options::presolve`]. **The shipped carry is [`On`](PresolveMode::On)** — the /
// ADR ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)) flip. As with the other selectors here, the `Default` impl is
// the row-gated regime ([`Auto`](PresolveMode::Auto)), not the carry:
// read [`Options::default`] to learn what the binary runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresolveMode {
    /// Never presolve. The escape hatch for benchmarking / correctness gating on the raw model
    /// and the historical/default (now superseded by [`Auto`](PresolveMode::Auto)).
    Off,
    /// Always presolve, unconditionally. **The default** since
    /// ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): with the
    /// aggregator in the pipeline, unconditional presolve is faster overall, retiring the row gate
    /// below.
    // Always presolve, unconditionally. **The shipped carry** since the / ADR
    // ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)) flip: the aggregator and the presolve-ON pipeline made
    // unconditional presolve the measured win, retiring the row gate below.
    On,
    /// **Not** what ships. Presolve only when the model's row count ≥
    /// [`PRESOLVE_AUTO_ROWS_THRESHOLD`]. Presolve can cost more than it saves on smaller models,
    /// because the pass-cost overhead exceeds the reduction saving; the row gate keeps presolve for
    /// large models without paying that overhead on small ones.
    // **Not** what ships. Presolve only when the model's
    // row count ≥ [`PRESOLVE_AUTO_ROWS_THRESHOLD`]. Post-measurements show presolve is a genuine win on the large hard-tier
    // instances (greenbea 1.53×, 80bau3b 0.97×) but net-negative on the medium tier (0.89×)
    // because pass-cost overhead exceeds the reduction saving on smaller models; the row gate
    // captures the former without paying overhead on the latter.
    Auto,
}

/// The shape of the dual CHUZR **full-scan sweep** — how the leaving-row choice reads each row's
/// primal infeasibility when it walks all `m` rows (the path a solve takes whenever the
/// index-driven candidate set of [`Options::slipstream_candidate_set`] is not engaged).
///
/// Both settings pick the **same row with the same score** — the maintained one derives the sweep's
/// exact `(viol, at, delta)` triple from one cached signed gap (IEEE negation is exact), so the two
/// are byte-identical; they differ only in speed. Selected on [`Options::row_choice_sweep`]. As with the
/// other selectors here, the `Default` impl ([`Gather`](ChuzrSweep::Gather)) is not the shipped
/// default: read [`Options::default`] to learn what the binary runs.
// Both arms pick the **same row with the same score** — the maintained arm derives the sweep's
// exact `(viol, at, delta)` triple from one cached signed gap (IEEE negation is exact), so the
// two are byte-identical; the only question is wall. Selected on [`Options::row_choice_sweep`].
// As with the other selectors here, there is no `Default` impl
// ([`Gather`](ChuzrSweep::Gather)), not the carry: read [`Options::default`] to learn what the
// binary runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChuzrSweep {
    /// Per row, gather `basis[i] → x[b], lo[b], hi[b]`, test the taboo masks, branch on the side of
    /// the violation, then form `viol²/wᵢ` — four dependent loads and two mask reads per row
    /// (`lp.simplex.method.dual.row_choice.sweep = "gather"`).
    // Per row, gather `basis[i] → x[b], lo[b], hi[b]`, test the taboo masks, branch on the side
    // of the violation, then form `viol²/wᵢ` — four dependent loads and two mask reads per row.
    // The pre-flip carry (`lp.simplex.method.dual.row_choice.sweep = "gather"`), the A arm of any re-race.
    Gather,
    /// Read a **maintained per-row violation array** beside the edge weight — the signed bound gap
    /// derived inside the dense `x_B` folds from the value they just wrote (and kept by the
    /// candidate set's note sites elsewhere) — so the scan is one branchless pass over two
    /// sequential arrays (`score = v²/wᵢ`, a feasible row's `0` never winning). The taboo masks are
    /// **hoisted**: tested on the winning candidate only, with a fall-back to the per-row-checked
    /// scan when the winner is masked (taboo rows are rare — a failed Farkas proof or a live cycle
    /// — so the common pass tests nothing per row). Bland's rule keeps its per-row scan. **The
    /// default** — ADR 0075 (the maintained-violation CHUZR sweep is the shipped default).
    // Read a **maintained per-row violation array** beside the edge weight — the signed bound
    // gap derived inside the dense `x_B` folds from the value they just wrote (and kept by the
    // candidate-set arm's note sites elsewhere) — so the scan is one branchless pass over two
    // sequential arrays (`score = v²/wᵢ`, a feasible row's `0` never winning). The taboo masks
    // are **hoisted**: tested on the winning candidate only, with a fall-back to the
    // per-row-checked scan when the winner is masked (taboo rows are rare — a failed Farkas
    // proof or a live cycle — so the common pass tests nothing per row). Bland's rule keeps its
    // per-row scan. **The shipped carry** —
    // ADR 0075 (the maintained-violation CHUZR sweep is the shipped default).
    Maintained,
}

/// Weight-maintenance tuning for the **dual steepest-edge** pricer. Pluggability Phase 1: these
/// were the flat `dual_dse_*` fields on the [`Options`] bag; they now live on the pricer's own
/// config, reached via [`DualConfig::dse`]. Read **only** by the [`Driver::Dual`] +
/// [`EdgeWeightMode::DualSteepestEdge`] path (ignored under Dantzig and the primal driver).
/// [`Default`] is the shipped default.
// Weight-maintenance tuning for the **dual steepest-edge** pricer (the DSE half of the dual
// carry). Pluggability Phase 1: these were the flat `dual_dse_*` fields on the [`Options`] bag;
// they now live on the pricer's own config, reached via [`DualConfig::dse`]. Read **only** by the
// [`Driver::Dual`] + [`EdgeWeightMode::DualSteepestEdge`] path (ignored under Dantzig and the
// primal driver). [`Default`] is the shipped carry arm.
#[derive(Debug, Clone)]
pub struct DseConfig {
    /// **DSE weight-rot guard — measurement seam (provisional).** When `Some(n)`, the DSE loop does
    /// an **exact whole-vector recompute** of the reference edge weights (`recompute_dse_weights`)
    /// every `n` accepted pivots, discarding the round-off the Forrest–Goldfarb recurrence accumulates.
    /// **Default `None`** (off — the lazy per-row CHUZR write-back is the only drift control). A
    /// measure-first probe superseded by the divergence-triggered [`smart_refresh`](Self::smart_refresh);
    /// not bit-identical when set (a recompute changes the pivot sequence).
    pub recompute_interval: Option<u64>,
    /// **DSE weight-rot guard — the smart trigger.** When `true`, the DSE loop does an **exact
    /// whole-vector recompute** of the reference edge weights on a 3-layer schedule
    /// (divergence-ratio > `DSE_DIVERGENCE_RATIO_MAX`, a rare periodic floor, and once per
    /// from-scratch refactorize) instead of the fixed
    /// [`recompute_interval`](Self::recompute_interval) cadence. Fires mostly on real rot, so a
    /// model without weight drift pays little. **On by default** (`true`); bit-identical to the
    /// pre-lazy write-back only when `false`.
    // **DSE weight-rot guard — the productized smart trigger.** When `true`, the DSE loop does an
    // **exact whole-vector recompute** of the reference edge weights on HiGHS's 3-layer schedule
    // (divergence-ratio > `DSE_DIVERGENCE_RATIO_MAX`, a rare periodic floor, and once per from-scratch
    // refactorize) instead of the fixed [`recompute_interval`](Self::recompute_interval) cadence. Fires
    // mostly on real rot, so a no-storm instance pays little. **Armed in the carry** (`true` —
    // promoted to the compiled default 2026-06-19 alongside the dual+DSE driver); bit-identical
    // to the pre-lazy write-back only when `false`.
    pub smart_refresh: bool,
    /// **sustain — trust the Forrest–Goldfarb recurrence across refactorizes** (exact weights at
    /// init only, the rank-1 sweep every pivot, no exact recompute mid-solve). When `true` (and `m
    /// ≥ DSE_SUSTAIN_MIN_ROWS`), the [`smart_refresh`](Self::smart_refresh) schedule is reshaped:
    /// the layer-3 refactorize-tied recompute and the periodic floor are **disabled** (only the
    /// divergence > 9 trigger remains as the safety net) and the sweep is **never skipped** on a
    /// refactorized pivot. Write-back-on-select and the accept-reject bar are untouched — pricing
    /// quality stays per-selection exact, so rot can cost re-choices, never iteration quality. **On
    /// by default** (`true`; the `m ≥ DSE_SUSTAIN_MIN_ROWS` gate keeps smaller solves on the
    /// unreshaped schedule). Not bit-identical vs `false` (weight FP drift can flip tie-adjacent
    /// pivots), but the optimum is the same.
    // **sustain — trust the Forrest–Goldfarb recurrence across refactorizes** (the HiGHS
    // schedule: exact weights at init only, the rank-1 sweep every pivot, no exact recompute
    // mid-solve). When `true` (and `m ≥ DSE_SUSTAIN_MIN_ROWS`), the [`smart_refresh`](Self::smart_refresh)
    // schedule is reshaped: the layer-3 refactorize-tied recompute and the periodic floor are
    // **disabled** (only the divergence > 9 trigger remains as the safety net) and the sweep is
    // **never skipped** on a refactorized pivot. Write-back-on-select and the accept-reject bar are
    // untouched — pricing quality stays per-selection exact, so rot can cost re-choices, never
    // iteration quality. **Armed in the carry** (`true` — promoted to the compiled default 2026-07-05,
    // on the verified Sprint ABBA v2 ON 0.9202; the `m ≥ DSE_SUSTAIN_MIN_ROWS` gate keeps
    // smaller solves on the unreshaped/schedule). Not bit-identical vs `false` (weight FP
    // drift can flip tie-adjacent pivots — Category-B, same-optimum gated).
    pub sustain: bool,
    /// **DSE-constant sweep seam.** Override the DSE CHUZR accept-threshold `DSE_ACCEPT_RATIO`
    /// (`0.25`): a cheap edge weight is accepted iff `cheap ≥ ratio · exact`, else the row is
    /// re-chosen. **Default `None`** (use the compiled const → byte-identical). Opt-in measurement
    /// seam; not bit-identical when set (changes the pivot path).
    // **DSE-constant sweep seam (csched007 storm de-risker).** Override the DSE CHUZR
    // accept-threshold `DSE_ACCEPT_RATIO` (`0.25`): a cheap edge weight is accepted iff
    // `cheap ≥ ratio · exact`, else the row is re-chosen. **Default `None`** (use the compiled const →
    // byte-identical carry). Opt-in measurement seam for the storm sweep; not bit-identical when
    // set (changes the pivot path).
    pub accept_ratio: Option<f64>,
    /// **DSE-constant sweep seam.** Override the divergence recompute trigger
    /// `DSE_DIVERGENCE_RATIO_MAX` (`f64::INFINITY` since
    /// ADR 0083 (the DSE divergence reset is removed: the field's weight schedule) — the reset
    /// never fires; `30.0` restores the earlier bar of
    /// ADR 0029 (relax the DSE divergence trigger 9 → 30)): the
    /// [`smart_refresh`](Self::smart_refresh) guard fires an exact whole-vector weight recompute
    /// when the worst per-CHUZR cheap/exact ratio exceeds this. `off` on the CLI is this seam at
    /// `∞`. **Default `None`** (use the const). Opt-in, not bit-identical when set.
    // **DSE-constant sweep seam.** Override the divergence recompute trigger
    // `DSE_DIVERGENCE_RATIO_MAX` (`f64::INFINITY` since ADR 0083 (the DSE divergence reset is removed: the field's weight schedule) — the reset never fires; `30.0`
    // reaches the pre-flip carry, ADR 0029 (relax the DSE divergence trigger 9 → 30)'s bar): the [`smart_refresh`](Self::smart_refresh)
    // guard fires an exact whole-vector weight recompute when the worst per-CHUZR cheap/exact
    // ratio exceeds this. `off` on the CLI is this seam at `∞`.
    // **Default `None`** (use the const). Opt-in, not bit-identical when set.
    pub divergence_max: Option<f64>,
    /// **DSE-constant sweep seam.** Override the CHUZR re-choice safety-cap multiple
    /// `DSE_MAX_RECHOOSE_PER_M` (`2`, i.e. cap = `2·m`) — a paranoia backstop that should not bind.
    /// Lowering truncates the correction (accepts a still-rotted row → measured iteration blow-ups).
    /// **Default `None`** (use the const). Opt-in, not bit-identical when set.
    pub max_rechoose_per_row: Option<u32>,
    /// **sustain size-gate override.** Override `DSE_SUSTAIN_MIN_ROWS` (`600`): the row count below
    /// which [`sustain`](Self::sustain) stays inactive and the unreshaped schedule runs. The bar
    /// was set before the batched recompute made recomputes cheaper, and some smaller models gain
    /// iterations from more frequent weight refreshes, so the economics below the bar are worth
    /// re-reading. **Default `None`** (use the const → byte-identical). Opt-in, not bit-identical
    /// when set below an instance's m.
    // **sustain size-gate override.** Override `DSE_SUSTAIN_MIN_ROWS` (`600`): the row
    // count below which [`sustain`](Self::sustain) stays inactive and the unreshaped/
    // schedule runs. The bar was calibrated before the batched recompute made recomputes
    // cheaper, and it excludes csched007 (m≈347 presolved) whose recompute storm is 80% of its
    // BTRANs — while the eta sweep showed csched007 gains double-digit iterations from more
    // frequent weight refreshes, so the sub-bar economics are live again. **Default `None`** (use
    // the const → byte-identical carry). Opt-in, not bit-identical when set below an instance's m.
    pub sustain_min_rows: Option<usize>,
    /// **slipstream member 3 — abandon steepest-edge when it stops paying for itself.** When
    /// `true`, the dual loop maintains a **per-role solve-density sensor** (the `τ` FTRAN's own
    /// result density kept apart from the pivotal-row BTRAN's and the entering column's) and asks
    /// once per pivot whether steepest-edge is still affordable *on this instance*. Once the cost
    /// criterion has been sustained, the solve switches to the Devex reference framework for good:
    /// no more `τ = B⁻¹ρ` FTRAN, no Forrest–Goldfarb sweep, no write-back-on-select, no `m`-BTRAN
    /// recompute.
    ///
    /// The criterion carries **both** a ratio term (an affordability ratio) and an **absolute**
    /// term, because a ratio alone cannot see a uniformly dense instance. **Its constants are
    /// provisional** — order-of-magnitude starting points, not yet fitted.
    ///
    /// **Default `false`**, and a no-op under any pricer but steepest-edge. Not bit-identical when
    /// it fires (it changes the pricer mid-solve); firing observables: [`Solution::dse_abandoned`]
    /// and [`Solution::dse_abandon_iter`].
    // The criterion carries **both** a ratio term (the same affordability ratio HiGHS measures) and an **absolute**
    // term, because a ratio alone cannot see a uniformly dense instance. **Its constants
    // are provisional** — order-of-magnitude starting points read off the measured cells, awaiting a
    // forge fitting (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate): never fitted on the suites).
    //
    // **Default `false`** — raced inside the slipstream configuration, not lever-swapped
    // into the carry, and a no-op under any pricer but steepest-edge. Not bit-identical when it
    // fires (it changes the pricer mid-solve); firing observables:
    // [`Solution::dse_abandoned`] and [`Solution::dse_abandon_iter`].
    pub abandon: bool,
    /// **ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — the accepted
    /// leaving row's weight is replaced by its exact norm before the recurrence consumes it**: the
    /// exact `ρᵀρ` from the row's BTRAN is written *before* the accept test, so the dual-update
    /// recurrence's new pivotal edge weight is always formed from the exact weight. Writing the
    /// exact value back only on a **reject** would let the recurrence consume the stored
    /// approximation on an accept, which the one-sided accept test bounds only from below (`≥
    /// 0.25·exact`) and never from above; every touched row would then inherit that error through
    /// `γ_new·αᵢ²`, and the new `w[p] = γ_new` would carry it forward. The exact value is already
    /// in hand (the CHUZR BTRAN), so this costs one store per pivot. **On by default** (`true`).
    /// `false` (`lp.simplex.method.dual.pricing.steepest.exact_on_accept = false`) writes back only
    /// on a reject. Not bit-identical between the two (it changes the pivot path).
    // **ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — the accepted leaving row's weight is replaced by its exact norm before the
    // recurrence consumes it**, the same choice HiGHS makes in its own row-choice step: the exact
    // `ρᵀρ` from the row's BTRAN
    // is written *before* the accept test, so the dual-update recurrence's new pivotal edge weight
    // is always formed from the exact weight. The pre-flip carry wrote the
    // exact value back only on a **reject**; on an accept the recurrence consumed the stored
    // approximation, which the one-sided accept test bounds only from below (`≥ 0.25·exact`) and
    // never from above. Every touched row then inherited that error through `γ_new·αᵢ²`, and the new
    // `w[p] = γ_new` carried it forward — the source of the rot the mid-solve `m`-BTRAN recompute
    // exists to reset. The exact value is already in hand (the CHUZR BTRAN), so this costs one store
    // per pivot. **Armed in the carry** (`true` — promoted on the Cruise ship-gate 0.8670 / Sprint
    // 0.8095, 22/22 same optimum; rechooses and mid-solve recomputes fall to zero on the large-`m`
    // cells). `false` (`lp.simplex.method.dual.pricing.steepest.exact_on_accept = false`) is the pre-flip carry, the A arm of any re-race.
    // Not bit-identical across the flip (it changes the pivot path).
    pub exact_on_accept: bool,
}

impl Default for DseConfig {
    fn default() -> Self {
        // The carry: `smart_refresh` + `sustain` armed; every sweep seam `None` ⇒ the
        // compiled const, so production tuning stays compile-time and byte-identical.
        Self {
            recompute_interval: None,
            smart_refresh: true,
            sustain: true,
            accept_ratio: None,
            divergence_max: None,
            max_rechoose_per_row: None,
            sustain_min_rows: None,
            // slipstream member 3: the DSE→Devex abandonment switch — off in the carry,
            // raced inside the slipstream configuration only.
            abandon: false,
            // ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence): the accepted row's exact weight feeds the recurrence, the same choice HiGHS
            // makes in its own row-choice step.
            exact_on_accept: true,
        }
    }
}

/// The **dual ratio-test** (leaving-step) config — the bound-flipping long-step (BFRT) and the
/// large-alpha pivot-growth band. Pluggability Phase 1: was `bound_flip_ratio` +
/// `dual_pivot_growth` on the [`Options`] bag; reached via [`DualConfig::ratio`]. Read only by the
/// [`Driver::Dual`] loop (ignored by the primal driver). [`Default`] is the shipped default.
// The **dual ratio-test** (leaving-step) config — the bound-flipping long-step (BFRT) and the
// large-alpha pivot-growth band. Pluggability Phase 1: was `bound_flip_ratio` +
// `dual_pivot_growth` on the [`Options`] bag; reached via [`DualConfig::ratio`]. Read only by the
// [`Driver::Dual`] loop (ignored by the primal driver). [`Default`] is the shipped carry arm.
#[derive(Debug, Clone)]
pub struct DualRatioConfig {
    /// **bound-flipping ratio test (BFRT).** When `true`, the phase-2 ratio test takes the **long
    /// step**: instead of stopping at the first breakpoint it extends the dual step *through* the
    /// breakpoints of **boxed** nonbasic variables, flipping each to its opposite bound, until the
    /// accumulated primal motion covers the leaving variable's full bound-to-bound delta — far
    /// fewer pivots on boxed LPs; inert on models with no boxed variables. Result value (not
    /// vertex) matches the standard smallest-ratio test. **On by default** (`true`); shares the
    /// bound-flip primitive with [`DualPhase1Mode::BoundFlip`].
    // **bound-flipping ratio test (BFRT).** When `true`, the phase-2 ratio test takes the **long
    // step**: instead of stopping at the first breakpoint it extends the dual step *through* the
    // breakpoints of **boxed** nonbasic variables, flipping each to its opposite bound, until the
    // accumulated primal motion covers the leaving variable's full bound-to-bound delta — far fewer
    // pivots on boxed LPs; inert on 0 %-boxed instances (`degen3`/`25fv47`). Result value (not vertex)
    // matches the standard smallest-ratio test. **Armed in the carry** (`true`, promotion —
    // ~5.9% broad-9 wall win); shares the bound-flip primitive with [`DualPhase1Mode::BoundFlip`].
    pub bound_flip: bool,
    /// **large-alpha pivot-quality band — the dual ratio test's Harris relaxation.** `None` (the
    /// default) keeps the exact smallest-ratio test. When `Some(τ)`, the ratio test runs the same
    /// **large-alpha** two-pass HiGHS runs: admit every breakpoint within a relative Harris band `τ·(1 + t_min)` of
    /// the minimum, then enter the one with the **largest pivot** among those (if it clears HiGHS's
    /// stable-pivot floor). Fewer, more stable pivots on degenerate rows. **Default `None`** (opt-in,
    /// ADR 0002 (Pluggable strategies)). Disabled under Bland and under BFRT. The same pivot-growth tolerance HiGHS exposes for its own dual simplex.
    pub pivot_growth: Option<f64>,
    /// **The movability screen.** Refuse ratio-test candidacy to **fixed** nonbasics
    /// (`lo == hi`). A variable that cannot move imposes no dual sign condition — its reduced cost
    /// may take any sign at optimality — so the ratio it would contribute bounds the dual step
    /// against a wall that does not exist. Measured cost of admitting them: fixed variables take the
    /// *minimum* ratio on 14.4% of BFRT calls on 80bau3b and 14.3% on greenbea.
    ///
    /// **Default `true`
    /// (ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))).**
    /// It reduces the iteration count, not only the per-iteration cost. `true` selects
    /// [`DualBfrtScreenedRatio`](crate::lp::DualBfrtScreenedRatio); `false` restores
    /// [`DualBfrtRatio`](crate::lp::DualBfrtRatio).
    ///
    /// **Known cost, not yet removed:** the test reads `lo`/`hi`, two indexed loads the candidate
    /// loop does not otherwise make, so models with no fixed nonbasics pay it for nothing. A
    /// fixed-variable marker already in a register would make it free. The *screen* is our name.
    // **Known cost, not yet removed:** the test reads `lo`/`hi`, two indexed loads the
    // candidate loop does not otherwise make, so cells with no fixed nonbasics pay it for nothing —
    // the node leg loses on both tiers. HiGHS's equivalent is free because its fixed-variable marker is already
    // in a register for its own multiply. Traced from HiGHS's fixed-variable exclusion; the
    // *screen* is our name.
    // **Default `true` — the carry (ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))).** Promoted on a ship-gate ABBA that won both tiers
    // (Sprint cross-section 0.9099, Cruise 0.9452, every cell `obj_ok`) and moved the *count* lane
    // no earlier lever reached: greenbea 3326 → 2611 iterations. `true` selects
    // [`DualBfrtScreenedRatio`](crate::lp::DualBfrtScreenedRatio); `false` restores
    // [`DualBfrtRatio`](crate::lp::DualBfrtRatio), the pre-behaviour.
    pub movability_screen: bool,
    /// **Relative small-pivot rejection — the dual ratio test's pivot-growth floor.** A chosen
    /// entering pivot `|α_pq|` is refused when it is below `rel · max_j |α_pj|` over the pivotal
    /// row's nonbasic entries, and the test re-selects with every such candidate excluded; when
    /// nothing else remains the row reports **no entering** — the dual-unbounded signal the
    /// Farkas-verified declaration path consumes. The absolute admission tolerance (`Ta`, escalating
    /// 1e-9 / 3e-8 / 1e-6 with the update count) cannot see this case: on an infeasible LP the dual
    /// objective climbs an unbounded ray and the pivotal row's genuine entries grow to 1e3–1e6, so a
    /// 1e-6 entry that clears `Ta` is numerically zero relative to its row. Taking it costs a dual
    /// step of 1e8–1e15, a basis whose next from-scratch factor is singular, and a rank-completion
    /// repair that throws the climb away — repeated every ~120 pivots on `vol1` (Netlib infeasible:
    /// 16 repairs, 1400 pivots to the pace-check abandon, 0.33 s for a proof that takes
    /// milliseconds once the ray is read correctly).
    ///
    /// **Default `Some(1e-9)`** — a relative pivot-growth floor checked on the chosen pivot after
    /// the ratio test, with the pivotal row's scale taken from the row's packed entries. Rather
    /// than refine the row and drop offending pivots one at a time, we exclude every candidate
    /// under the floor in one retry pass, and the no-entering path's fresh refactorize plus the
    /// Farkas proof stand in for the refinement — a spurious no-entering never declares. `None`
    /// switches the floor off (`lp.simplex.method.dual.ratio_test.small_pivot_rel = "off"`). Zero
    /// cost where it never fires: the row's largest entry is scanned only when the chosen pivot is
    /// below `1e-2` (a larger pivot could be refused only by a row whose largest entry exceeds
    /// `1e7`), so a healthy ratio test pays one compare.
    // **Default `Some(1e-9)`** — a relative pivot-growth floor checked on the chosen pivot after
    // the ratio test (the same approach as HiGHS), with the pivotal row's scale taken from the
    // row's packed entries. Rather than refine the row and drop offending pivots one at a time,
    // we exclude every candidate under the floor in one retry pass, and the no-entering path's
    // fresh refactorize plus the Farkas proof stand in for the refinement — a spurious
    // no-entering never declares. `None` switches the floor off
    // (`lp.simplex.method.dual.ratio_test.small_pivot_rel = "off"`), the pre-fix carry. Zero cost where it never fires: the row's
    // largest entry is scanned only when the chosen pivot is below `1e-2` (a larger pivot could
    // be refused only by a row whose largest entry exceeds `1e7`), so a healthy ratio test pays
    // one compare.
    pub small_pivot_rel: Option<f64>,
    /// **Default `true`** — refuse a chosen pivot that is below the resolution of its entering
    /// column: a pivot under `1e-6` by its row is checked against the column's FTRAN image before
    /// any bound flip is applied, and refused when it is at most `2⁸` machine epsilons of the
    /// column's largest entry. Such a number has no correct digit, and the basis after the pivot
    /// is singular to working precision. A refusal re-runs the ratio test without the candidate,
    /// as the relative floor does, so a row whose only candidates are of this kind reports no
    /// entering column and the Farkas proof decides. The row-relative floor cannot see the case:
    /// the row's entries are small, the column's are not. `false` takes the pivot
    /// (`lp.simplex.method.dual.ratio_test.unresolved_pivot = false`). The check costs one compare
    /// on a pivot of `1e-6` or more, and `1e-6` is the pivot tolerance's top tier, so the extra
    /// FTRAN runs within twenty updates of a refactorize only.
    pub unresolved_pivot: bool,
    /// **Crossing cap** (default off): a candidate the ratio test passes may cross its sign by at
    /// most what remains of the feasibility tolerance *after what it has already crossed*, instead
    /// of by a full tolerance on every pivot. On a massively tied dual (a hundred-way group 0 on an
    /// all-boxed model) the per-pivot allowance accumulates across the pivots that pass the same
    /// candidates, outruns the ~1e-6 cost perturbation and hands the recompute-time repair hundreds
    /// of boxed columns to flip per refactorize. Changes the pivot path, not the optimum.
    // **Crossing cap** (default-off race arm): a candidate the ratio test passes may cross its
    // sign by at most what remains of the feasibility tolerance *after what it has already
    // crossed*, instead of by a full tolerance on every pivot. On a massively tied dual (a
    // hundred-way group 0 on an all-boxed model) the per-pivot allowance accumulates across the
    // pivots that pass the same candidates, outruns the ~1e-6 cost perturbation and hands the
    // recompute-time repair hundreds of boxed columns to flip per refactorize — the storm that
    // makes `neos-957323`'s child 225× the field's path. Same-optimum path change, math-gated.
    pub crossing_cap: bool,
    /// **The first group's absorption stop, before the heap**
    /// (ADR 0100 (the first group's stop is decided before the heap is built), the default): the
    /// walk-skip pre-check already decides a first-group stop from the unsorted breakpoints when
    /// the group holds a non-boxed member. With this on it also decides the absorption stop — the
    /// group all boxed and its `Σ |α|·width`, summed in array order, covering the leaving
    /// variable's step by a `1e-8` margin (a bound on the reordering error against the walk's
    /// sorted-order sum, two orders above it) — and skips the heapify and the walk exactly as the
    /// non-boxed skip does: `consumed` is the same band count, no flip is taken, the entering is
    /// the deferred standard pick. A sum inside the margin runs the walk. Byte-identical by
    /// construction; debug builds run the walk and assert the prediction. Observable:
    /// `Solution::bfrt_g1_absorb_skips`. `false` runs the walk
    /// (`lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort = false`).
    // **The first group's absorption stop, before the heap** (ADR 0100 (the first group's stop is decided before the heap is built), the default): the
    // walk-skip pre-check already decides a first-group stop from the unsorted
    // breakpoints when the group holds a non-boxed member. With this on it also decides the
    // absorption stop — the group all boxed and its `Σ |α|·width`, summed in array order,
    // covering the leaving variable's step by a `1e-8` margin (a bound on the reordering error
    // against the walk's sorted-order sum, two orders above it) — and skips the heapify and the
    // walk exactly as the non-boxed skip does: `consumed` is the same band count, no flip is
    // taken, the entering is the deferred standard pick. A sum inside the margin runs the walk.
    // Byte-identical by construction; debug builds run the walk and assert the prediction.
    // Observable: `Solution::bfrt_g1_absorb_skips`. `false` reaches the carry's walk
    // (`lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort = false`).
    pub absorb_first_group_before_sort: bool,
}

/// The default [`DualRatioConfig::small_pivot_rel`]: the dual ratio test's relative pivot-growth floor.
pub const DUAL_SMALL_PIVOT_REL: f64 = 1e-9;

/// The default [`Options::reopt_pivot_budget_ratio`]: the warm child's pivot budget as a fraction
/// of the dive root's own pivot count. `1.0` — one whole root — is the value
/// ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) shipped
/// `lp.simplex.dive.pivot_budget = "on"` with.
// The default [`Options::reopt_pivot_budget_ratio`]: the warm child's pivot budget as a fraction
// of the dive root's own pivot count. **Fitted on the forge corpus**, never on a benchmark suite
// (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)). `1.0` — one whole root — is the value ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge) shipped `lp.simplex.dive.pivot_budget = "on"`
// with, and is what this constant holds until the forge sweep replaces it.
pub const REOPT_PIVOT_BUDGET_RATIO: f64 = 1.0;

/// **The dual's refactorize churn guard: the window.** Every this many dual phase-2 pivots the loop
/// counts the factorizations it rebuilt in them; see [`REFACTOR_CHURN_EVERY`].
pub const REFACTOR_CHURN_WINDOW: u64 = 500;

/// **The dual's refactorize churn guard: the rate.** A window of [`REFACTOR_CHURN_WINDOW`] pivots
/// that rebuilt the factorization on at least one pivot in this many ends the solve as a numerical
/// failure ([`StopReason::RefactorChurn`](crate::lp::solution::StopReason::RefactorChurn)). A
/// healthy solve rebuilds every hundred pivots or so, on the eta budget and the occasional drift
/// check; a loop that rebuilds on one pivot in four is reacting to its own noise, and on models
/// whose rows span `10^12` with scaling off it does so until the iteration cap (two rebuilds in
/// three pivots, the alpha cross-check firing on cancellation). The bar is a rate, not a fitted
/// value: across the 93 Netlib, 29 infeasible Netlib and 371 Mészáros models no 500-pivot window
/// rebuilt more than 1.6 % of its pivots, sixteen times below it.
pub const REFACTOR_CHURN_EVERY: u64 = 4;

/// The default [`Options::reopt_tau_guard_min_pivots`]: how many evaluated pivots the warm child's
/// τ-cost guard lets the per-role density sensor settle for before reading it. The sensor is the
/// abandonment switch's `0.05` EWMA, so 32 samples carry it past 80% of the way from its seed to
/// the child's true reading; a smaller settle reads the warm-up, a larger one spends more dense τ
/// solves proving what the first dozen already showed. **Provisional and unfitted**: the value is
/// the sensor's own settle time rather than a fit — the same standing as `PRICE_COL_DENSITY`.
// The default [`Options::reopt_tau_guard_min_pivots`]: how many evaluated pivots the warm
// child's τ-cost guard lets the per-role density sensor settle for before reading it. The
// sensor is the abandonment switch's `0.05` EWMA, so 32 samples carry it past 80% of the way
// from its seed to the child's true reading; a smaller settle reads the warm-up, a larger one
// spends more dense τ solves proving what the first dozen already showed. **Provisional and
// unfitted**: the forge corpus has no dive in the dense-τ regime the guard exists for (no baked
// child reaches `τ·m` above the absolute bar), so the value is the sensor's own settle time
// rather than a fit — the same standing as `PRICE_COL_DENSITY`. Fitting belongs on the forge
// (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)), never on the suites.
pub const REOPT_TAU_GUARD_MIN_PIVOTS: u64 = 32;

impl Default for DualRatioConfig {
    fn default() -> Self {
        // The carry: BFRT armed; the large-alpha band off (exact smallest-ratio test); the
        // movability screen off (fixed nonbasics still admitted, as before).
        Self {
            bound_flip: true,
            pivot_growth: None,
            movability_screen: true,
            small_pivot_rel: Some(DUAL_SMALL_PIVOT_REL),
            unresolved_pivot: true,
            crossing_cap: false,
            // ADR 0100 (the first group's stop is decided before the heap is built): the first group's absorption stop is decided before the heap is built.
            absorb_first_group_before_sort: true,
        }
    }
}

/// The **dual positive-edge** pricing decorator config (Omer/Towhidi/Soumis 2015). It overlays a
/// *degeneracy compatibility filter* on the base (DSE) leaving-row merit: among the infeasible
/// candidate rows the base pricer scores within a band of the best, prefer one whose pivot is
/// **non-degenerate** (positive-length step). Pluggability Phase 1: was `dual_positive_edge` +
/// `dual_positive_edge_psi` on the [`Options`] bag; reached via [`DualConfig::positive_edge`]. Read
/// only by the [`Driver::Dual`] loop. [`Default`] is the shipped (armed) default.
// The **dual positive-edge** pricing decorator config (Omer/Towhidi/Soumis 2015). It overlays
// a *degeneracy compatibility filter* on the base (DSE) leaving-row merit: among the infeasible
// candidate rows the base pricer scores within a band of the best, prefer one whose pivot is
// **non-degenerate** (positive-length step). Pluggability Phase 1: was `dual_positive_edge` +
// `dual_positive_edge_psi` on the [`Options`] bag; reached via [`DualConfig::positive_edge`]. Read
// only by the [`Driver::Dual`] loop. [`Default`] is the shipped (armed) carry arm.
#[derive(Debug, Clone)]
pub struct PositiveEdgeConfig {
    /// **dual positive-edge — on by default.** When `true`, the dual leaving-row selection
    /// (`dual_choose_leaving`, CHUZR) overlays the degeneracy compatibility filter on the base DSE
    /// merit (the compatibility partition is rebuilt on a cadence, so its FTRAN amortizes; it does
    /// **not** replace the DSE ranking, only breaks its near-ties toward a productive step). Not
    /// bit-identical; set `false` to turn it off. Ignored under the primal driver.
    // **dual positive-edge — ARMED in the carry (default-on, verified 0.855× broad-9 wall win,
    // since 2026-06-19).** When `true`, the dual leaving-row selection (`dual_choose_leaving`,
    // CHUZR) overlays the degeneracy compatibility filter on the base DSE merit (the compatibility
    // partition is rebuilt on a cadence, so its FTRAN amortizes; it does **not** replace the DSE
    // ranking, only breaks its near-ties toward a productive step). Non-bit-identical → oracle-gated;
    // set `false` to recover the pre-carry. Ignored under the primal driver.
    pub enabled: bool,
    /// **positive-edge band/preference factor `psi ∈ (0,1]`** (the rule's band factor). A
    /// compatible row is preferred whenever its merit clears `psi · best_incompatible` — a *gated
    /// preference*, not a tie-break: smaller `psi` is more aggressive, and `psi ≥ 1` disables the
    /// preference (pure DSE — the bit-identical-to-off control the oracle gate relies on). `None` (the
    /// default) uses the armed default `POSITIVE_EDGE_DEFAULT_PSI` (`0.5`, the rule's reference value), so
    /// [`enabled`](Self::enabled)`: true` alone steers. Ignored unless [`enabled`](Self::enabled) is
    /// `true` and the dual+DSE driver is active.
    pub psi: Option<f64>,
}

impl Default for PositiveEdgeConfig {
    fn default() -> Self {
        // The carry: PE armed at the verified band `Some(0.5)` — the exact value the
        // carry-identity guard asserts.
        Self {
            enabled: true,
            psi: Some(0.5),
        }
    }
}

/// The **dual driver**'s strategy config — the tuning the [`Driver::Dual`] loop reads, nested by
/// owner (pluggability Phase 1). It aggregates the dual steepest-edge pricer's [`DseConfig`], the
/// dual ratio test's [`DualRatioConfig`], the positive-edge decorator's [`PositiveEdgeConfig`], and
/// the phase-2 cost-perturbation policy. Reached via [`Options::dual`]. [`Default`] is the shipped
/// default (each sub-config already defaults to its shipped value, `perturb` is `false`, and
/// `perturb_on_boundflip_phase1` is `true` —
/// ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)).
/// **When per-pass absorption of boxed crossings is live** (`DualConfig::absorb_gate`).
///
/// Absorbing a boxed crossing at the pass
/// (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute))
/// helps where the recompute would otherwise flip a storm of them, and hurts where the recompute
/// would have flipped a handful cheaply: there the same columns are absorbed again and again, and
/// the accumulated cost shifts distort the costs and cost pivots. The two cases re-cross alike;
/// what separates them is the recompute — a storm flips more columns than the pivots that produced
/// them.
// The **dual driver**'s strategy config — the tuning the [`Driver::Dual`] loop reads, nested by owner
// (pluggability Phase 1). It aggregates the dual steepest-edge pricer's [`DseConfig`], the dual
// ratio test's [`DualRatioConfig`], the positive-edge decorator's [`PositiveEdgeConfig`], and the
// phase-2 cost-perturbation policy. Reached via [`Options::dual`]. [`Default`] is the
// shipped carry arm (each sub-config already defaults to its carry value, `perturb` is `false`, and
// `perturb_on_boundflip_phase1` is `true` — ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)).
// **When per-pass absorption of boxed crossings is live** (`DualConfig::absorb_gate`).
//
// Absorbing a boxed crossing at the pass (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute)) wins where the recompute would otherwise
// flip a storm of them (neos-957323's tied nodes: 212k flips) and loses where the recompute
// would have flipped a handful cheaply: support10 absorbs the same columns 700k times over
// 54k pivots, the accumulated cost shifts distort the costs, and the dual walks 57% more
// pivots. The two cells re-cross alike; what separates them is the recompute — a storm flips
// more columns than the pivots that produced them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbsorbGate {
    /// The default
    /// (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute)):
    /// absorb from the first pass.
    // The carry (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute)): absorb from the first pass.
    Always,
    /// Absorb only after a recompute has flipped more boxed columns than the pivots since the
    /// previous recompute — the storm signature, read live and latched for the solve. Before
    /// that the crossings are the recompute's, as under `lp.simplex.method.dual.ratio_test.absorb.crossings = false`.
    AfterStorm,
}

#[derive(Debug, Clone)]
pub struct DualConfig {
    /// The dual steepest-edge pricer's weight-maintenance tuning.
    pub dse: DseConfig,
    /// The dual ratio test's long-step + pivot-growth config.
    pub ratio: DualRatioConfig,
    /// The dual positive-edge pricing decorator config.
    pub positive_edge: PositiveEdgeConfig,
    /// **anti-degeneracy dual cost perturbation.** When `true`, the [`Driver::Dual`] perturbs the
    /// costs (directed toward each variable's dual-feasible bound) before phase 2 — but **only when
    /// the basis is not already near-optimal** — to break ties/degeneracy that stall the dual on
    /// ill-conditioned instances. The perturbation is removed at the cleanup / declaration
    /// boundary, so the returned optimum is at the **true** costs. **Default `false`** (opt-in,
    /// ADR 0002 (Pluggable strategies)); ignored by the primal driver and by a warm-started dual
    /// root. Uses a fixed RNG seed for reproducibility. Note: DSE turns perturbation on regardless
    /// (see `effective_dual_perturb`), so by default it is effectively armed via the DSE path.
    // **anti-degeneracy dual cost perturbation.** When `true`, the [`Driver::Dual`] perturbs the
    // costs (directed toward each variable's dual-feasible bound) before phase 2 — but **only when the
    // basis is not already near-optimal** — to break ties/degeneracy that stall the dual on
    // ill-conditioned instances (HiGHS's cost-perturbation step).
    // The perturbation is removed at the cleanup / declaration boundary, so the returned optimum is at the **true** costs. **Default `false`**
    // (opt-in, ADR 0002 (Pluggable strategies)); ignored by the primal driver and by a warm-started dual root. Uses a fixed
    // RNG seed for reproducibility (ADR 0003 (Benchmark harness orchestration)). Note: DSE turns perturbation on regardless (see
    // `effective_dual_perturb`), so under the carry it is effectively armed via the DSE path.
    pub perturb: bool,
    /// **Perturb on the bound-flip path too.** Without this the perturbation is applied only on the
    /// cost-shift phase-1 path (`driver.rs`); the bound-flip phase 1 — the default, and the path
    /// many models take end to end — would never perturb, so those solves would run at exact costs.
    /// When `true`, the same perturbation is applied at the bound-flip handoff (before the
    /// true-bounds phase 2; the basis is dual-feasible there, so the placement-keyed sign is right)
    /// and stripped before the primal cleanup, mirroring the cost-shift path. **Default `true` —
    /// ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)**
    /// (`lp.simplex.method.dual.perturbation.on_boundflip_phase1 = false` turns it off). Firing observable:
    /// `Solution::perturb_bound_flip_applied`.
    // **Perturb on the bound-flip path too.** The perturbation is applied only on the
    // cost-shift phase-1 path (`driver.rs`); the bound-flip phase 1 — the default, and the path every
    // cell where it succeeds takes end to end (degen3, 25fv47, greenbea, CMS750_4 all run
    // `phase1.iters == iters` on it) — never perturbs, so those solves run at exact costs while HiGHS
    // perturbs every dual solve at start. When `true`, the same perturbation is applied at the
    // bound-flip handoff (before the true-bounds phase 2; the basis is dual-feasible there, so the
    // placement-keyed sign is right) and stripped before the primal cleanup, mirroring the cost-shift
    // path. **Default `true` — ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)** (`lp.simplex.method.dual.perturbation.on_boundflip_phase1 = false` is the pre-flip carry):
    // the ship-gate read Cruise 0.9246 within-run against the ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) carry (dense 0.9221, node
    // 0.8899, degenerate 0.9378 WIN; sparse 1.0794 at its null's edge), Sprint 0.9978, every cell
    // at the same optimum; traininstance6 1582 → 117 pivots, neos-662469 0.96 → 0.64 s. Firing
    // observable: `Solution::perturb_bound_flip_applied`.
    pub perturb_on_boundflip_phase1: bool,
    /// **Perturb before the synthetic phase 1** — the published timing of the dual cost
    /// perturbation (Koberstein 2005; Huangfu & Hall 2018): applied at the *start* of the dual
    /// solve, so the bound-flip phase-1 subproblem runs on perturbed costs, and carried through the
    /// handoff into the true-bounds phase 2 where it is stripped as the handoff-applied one is. The
    /// default (`false`) runs the subproblem at the exact costs and perturbs only at the handoff
    /// ([`perturb_on_boundflip_phase1`](Self::perturb_on_boundflip_phase1)). Applied on the true bounds before the
    /// synthetic seating (the near-optimal gate reads the true problem), sign keyed on the cold
    /// seats — for a dual-infeasible nonbasic it shrinks the wrong-signed reduced cost by the
    /// perturbation's magnitude and never crosses zero. A nonzero phase-1 optimum on the perturbed
    /// costs is re-judged at the exact costs before anything is declared. Default off; firing
    /// observable `Solution::perturb_before_phase1_applied`.
    // **Perturb before the synthetic phase 1** — the published timing of the dual cost
    // perturbation (Koberstein 2005; Huangfu & Hall 2018): applied at the *start* of the dual
    // solve, so the bound-flip phase-1 subproblem runs on perturbed costs, and carried through the
    // handoff into the true-bounds phase 2 where it is stripped as the handoff-applied one is. The
    // carry (`false`) runs the subproblem at the exact costs and perturbs only at the handoff
    // ([`perturb_on_boundflip_phase1`](Self::perturb_on_boundflip_phase1)). Applied on the true bounds before the
    // synthetic seating (the near-optimal gate reads the true problem), sign keyed on the cold
    // seats — for a dual-infeasible nonbasic it shrinks the wrong-signed reduced cost by the
    // perturbation's magnitude and never crosses zero. A nonzero phase-1 optimum on the perturbed
    // costs is re-judged at the exact costs before anything is declared. Default-off race arm;
    // firing observable `Solution::perturb_before_phase1_applied`.
    pub perturb_before_phase1: bool,
    /// **Perturb a WARM re-solve at entry, ungated** (`false` by default, byte-identical).
    /// `reoptimize`'s entry applies the dual cost perturbation through the near-optimal gate: a
    /// child whose primal infeasibility is small declines it, so a genuinely short re-solve does
    /// not pay the perturbation's strip and primal cleanup. When the gate is wrong the drift it
    /// would have prevented is repaired later, at the first recompute that exposes it
    /// (`dual_correct_infeasibilities_at_recompute`, the recompute-time repair).
    ///
    /// `true` applies it unconditionally at entry instead. On satellites2-60-fs's node `s0_d3` the
    /// lazy repair reaches -30.0 in 7,207 pivots / 9.6 s where entry-time perturbation takes 1,070
    /// pivots / 2.5 s; on tiny nodes the strip and cleanup are the whole re-solve, which is why
    /// the gate exists. Only a WARM workload can measure the trade — a cold solve is perturbed at
    /// entry on either setting — and `Solution::perturb_warm_entry_declined` says how much of one
    /// the two arms can even differ on: it counts the entries the gate turned down, which is
    /// exactly the set `true` perturbs instead.
    ///
    /// Cold paths are untouched: this reads only at `reoptimize`'s entry.
    // **Perturb a WARM re-solve at entry, ungated** (`false` — the byte-identical carry).
    // `reoptimize`'s entry applies the dual cost perturbation through the near-optimal gate: a
    // child whose primal infeasibility is small declines it, so a genuinely short re-solve does
    // not pay the perturbation's strip and primal cleanup. When the gate is wrong the drift it
    // would have prevented is repaired later, at the first recompute that exposes it
    // (`dual_correct_infeasibilities_at_recompute`, the recompute-time repair).
    pub perturb_warm_at_entry: bool,
    /// **Which costs the perturbation touches** — see [`PerturbScope`]. `Nonbasic` is the default
    /// (seat-directed, basic columns untouched); `All` is the published form (every structural by
    /// bound type, basic included, logicals at a `1e-12` base). Applies wherever
    /// `dual_apply_perturbation` runs — the cost-shift path, the bound-flip handoff and a warm
    /// re-solve alike.
    /// Firing observable of the `All` scope: `Solution::perturb_basic_applied` (`0` under
    /// `Nonbasic` by construction).
    // **Which costs the perturbation touches** — see [`PerturbScope`]. `Nonbasic` is the carry
    // (seat-directed, basic columns untouched); `All` is the published form (every structural
    // by bound type, basic included, logicals at a `1e-12` base). Applies wherever
    // `dual_apply_perturbation` runs — the cost-shift path, the bound-flip handoff and a warm
    // re-solve alike.
    // Firing observable of the `All` scope: `Solution::perturb_basic_applied` (`0` under
    // `Nonbasic` by construction).
    pub perturb_scope: PerturbScope,
    /// **Diagnostic: the cost perturbation's magnitude multiplier** on a `5e-7` base — `1.0` is the
    /// default. A measurement knob for massively dual-degenerate all-boxed models, where the
    /// default magnitude can leave most pivots at a zero dual step.
    // **Probe: the cost perturbation's magnitude multiplier** on HiGHS's `5e-7` base — `1.0` is
    // the carry. A measurement knob for the massively dual-degenerate all-boxed nodes where the
    // carry's magnitude leaves 72 % of pivots at a zero dual step (`neos-957323`, the rebuilt
    // Tempo's worst cell); never a default until the ship-gate says so.
    pub perturb_multiplier: f64,
    /// **The default
    /// (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute)):
    /// a boxed candidate's sign crossing is absorbed at the pass.** After the dual update, a boxed
    /// nonbasic in the pivot row's support whose reduced cost has crossed its sign by at most the
    /// tolerance is cost-shifted back to exactly zero — the same recorded shift the recompute-time
    /// repair applies to a non-boxed candidate, taken at the pass instead of left to become a
    /// primal flip at the recompute. On all-boxed tied node relaxations those flips otherwise
    /// become a storm. Non-boxed crossings stay the recompute's. The entering choice is untouched.
    /// `lp.simplex.method.dual.ratio_test.absorb.crossings = false` turns it off; observable
    /// `Solution::absorbed_crossings`.
    // **The carry (since 2026-09-03, ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute)): a boxed candidate's sign crossing is absorbed at
    // the pass.** After the dual update, a boxed nonbasic in the pivot row's support whose reduced
    // cost has crossed its sign by at most the tolerance is cost-shifted back to exactly zero —
    // the same recorded shift the recompute-time repair applies to a non-boxed candidate, taken
    // at the pass instead of left to become a primal flip at the recompute. On the all-boxed
    // tied node relaxations the flips were the storm (neos-957323's child: 212k flips, 149k
    // pivots → 5k and 18k). Non-boxed crossings stay the recompute's. The entering choice is
    // untouched. Tempo ABBA 0.8571 at the same optimum on every cell. `lp.simplex.method.dual.ratio_test.absorb.crossings = false`
    // is the pre-promotion carry; observable `Solution::absorbed_crossings`.
    pub absorb_crossings: bool,
    /// When the absorption is live ([`AbsorbGate`]): from the first pass (the default), or only
    /// after a recompute has read a flip storm (`lp.simplex.method.dual.ratio_test.absorb.gate =
    /// "storm"`).
    // When the absorption is live ([`AbsorbGate`]): from the first pass (the carry), or only
    // after a recompute has read a flip storm. A race arm (`lp.simplex.method.dual.ratio_test.absorb.gate = "storm"`).
    pub absorb_gate: AbsorbGate,
    /// **Absorb each boxed column at most once per recompute interval**
    /// (`lp.simplex.method.dual.ratio_test.absorb.once`). Repeated re-absorption of the same boxed
    /// columns accumulates shifts that cost pivots. With this on, a column's first crossing since
    /// the last from-scratch recompute is absorbed as usual; a second crossing is left standing for
    /// the recompute to flip (the column wants its other bound), so no shift can pile up.
    /// Constant-free. Default off; observable `Solution::absorb_once_deferred`.
    // **Absorb each boxed column at most once per recompute interval** (`lp.simplex.method.dual.ratio_test.absorb.once`).
    // The absorption's named loss is re-absorption: on support10 the same boxed columns are
    // shifted 700k times over 54k pivots and the accumulated shifts cost 57% more pivots. Under
    // this arm a column's first crossing since the last from-scratch recompute is absorbed as
    // the carry does; a second crossing is left standing for the recompute to flip (the column
    // wants its other bound), so no shift can pile up. Constant-free. A race arm, default off;
    // observable `Solution::absorb_once_deferred`.
    pub absorb_once: bool,
    /// **Absorb a boxed column only while its accumulated absorbed shift stays within
    /// `optimality_tol`** (`lp.simplex.method.dual.ratio_test.absorb.bounded`). What the absorption
    /// hides per column is the sum of the shifts it recorded; inside the tolerance the column is
    /// still within tolerance of feasible at the true costs, past it the column is genuinely
    /// infeasible and wants its other bound — its crossing is left standing for the recompute's
    /// flip. The bound is the tolerance the crossings are already judged by, so no new constant.
    /// Default off; observable `Solution::absorb_bounded_deferred`.
    // **Absorb a boxed column only while its accumulated absorbed shift stays within
    // `optimality_tol`** (`lp.simplex.method.dual.ratio_test.absorb.bounded`). What the absorption hides per column is the
    // sum of the shifts it recorded; inside the tolerance the column is still within tolerance
    // of feasible at the true costs, past it the column is genuinely infeasible and wants its
    // other bound — its crossing is left standing for the recompute's flip. The bound is the
    // tolerance the crossings are already judged by, so no new constant. A race arm, default
    // off; observable `Solution::absorb_bounded_deferred`.
    pub absorb_bounded: bool,
    /// **The absorption walks only what can have crossed**
    /// (ADR 0101 (the absorption walks only what can have crossed), the default): on the sparse-α
    /// path the reduced-cost update tests the value it just wrote — the same `crossing_candidate`
    /// superset the dense path already uses — and the absorption walks the survivors instead of the
    /// touched support; on a **zero dual step**, when no reduced cost moved, the absorption walks a
    /// standing-candidate list — every nonbasic candidate at the last from-scratch recompute, each
    /// pivot's flipped columns and its leaving variable, kept a set by a one-byte mark and pruned
    /// on every walk — against the row, instead of re-walking the support to absorb the crossings
    /// the recompute left inside the tolerance. Live under the default absorption settings only
    /// (every pass absorbing, no deferral). Byte-identical by construction; debug builds check
    /// every column the support walk would absorb against the list before the walk. Observables:
    /// `Solution::absorb_sparse_candidate_walks`, `Solution::absorb_standing_walks`. `false` runs
    /// the support walks (`lp.simplex.method.dual.ratio_test.absorb.collect_sparse = false`).
    // **The absorption walks only what can have crossed** (ADR 0101 (the absorption walks only what can have crossed), the default): on the
    // sparse-α path the reduced-cost update tests the value it just wrote — the same
    // `crossing_candidate` superset the dense path already uses — and the absorption walks the
    // survivors instead of the touched support; on a **zero dual step**, when no reduced cost
    // moved, the absorption walks a standing-candidate list — every nonbasic candidate at the
    // last from-scratch recompute, each pivot's flipped columns and its leaving variable, kept a
    // set by a one-byte mark and pruned on every walk — against the row, instead of re-walking
    // the support to absorb the crossings the recompute left inside the tolerance. Live under
    // the carry's absorption arms only (every pass absorbing, no deferral). Byte-identical by
    // construction; debug builds check every column the support walk would absorb against the
    // list before the walk. Observables: `Solution::absorb_sparse_candidate_walks`,
    // `Solution::absorb_standing_walks`. `false` reaches the carry's support walks
    // (`lp.simplex.method.dual.ratio_test.absorb.collect_sparse = false`).
    pub absorb_collect_sparse: bool,
}

impl Default for DualConfig {
    fn default() -> Self {
        Self {
            dse: DseConfig::default(),
            ratio: DualRatioConfig::default(),
            positive_edge: PositiveEdgeConfig::default(),
            perturb: false,
            // ADR 0053: the bound-flip handoff is perturbed like every HiGHS dual solve is.
            perturb_on_boundflip_phase1: true,
            perturb_before_phase1: false,
            perturb_warm_at_entry: false,
            perturb_scope: PerturbScope::Nonbasic,
            perturb_multiplier: 1.0,
            absorb_crossings: true,
            absorb_gate: AbsorbGate::Always,
            absorb_once: false,
            absorb_bounded: false,
            // ADR 0101: the absorption walks only what can have crossed.
            absorb_collect_sparse: true,
        }
    }
}

/// Test-only / debug seams — internal budgets a correctness test overrides on a *tiny* instance to
/// exercise a fallback the production window makes unreachable; production leaves them `None`.
/// Pluggability Phase 1: lifted off the [`Options`] bag (they are not production knobs) into
/// [`Options::debug`]. Both default `None` (⇒ the production window / trigger — byte-identical).
// Test-only / debug seams — internal budgets a correctness gate overrides on a *tiny* instance to
// exercise a fallback the production window makes unreachable; production leaves them `None`.
// Pluggability Phase 1: lifted off the [`Options`] bag (they are not production knobs) into
// [`Options::debug`]. Both default `None` (⇒ the production window / trigger — byte-identical carry).
#[derive(Debug, Clone, Default)]
pub struct DebugSeams {
    /// Iteration count after which the **dual** loop switches to Bland's anti-cycling rule.
    /// `None` (the default) keeps the production trigger `ntot·8 + 200` — the byte-identical fast path.
    /// A correctness gate sets it low to force the lowest-index Bland path on a real instance without a
    /// fragile large-instance floating-point stream (`tests/it/dual_driver_gate.rs` Gate 2).
    pub dual_bland_iters: Option<u64>,
    /// **bound-flip post-handoff early-abandon window override** (test seam, same shape as
    /// [`dual_bland_iters`](Self::dual_bland_iters)). `None` (the default) defers to the
    /// [`Options::boundflip_pace`] policy window (`max(ntot, floor)`). `Some(n)` sets the window
    /// to **exactly `n`** (NOT `max(ntot, n)`): a test needs to trip the budget on a tiny
    /// degenerate LP whose post-handoff loop grinds only a few dozen iters — far below its own
    /// `ntot` — so the override must set the window *below* `ntot`, which `max(ntot, n)` could
    /// never do. Test-only (no CLI flag); production leaves it `None`.
    // **bound-flip post-handoff early-abandon window override** (test seam, same shape as
    // [`dual_bland_iters`](Self::dual_bland_iters)). `None` (the default) defers to the
    // [`Options::boundflip_pace`] policy window (`max(ntot, floor)`). `Some(n)` sets the window to
    // **exactly `n`** (NOT `max(ntot, n)`): a gate needs to trip the budget on a tiny degenerate LP
    // whose post-handoff loop grinds only a few dozen iters — far below its own `ntot` — so the
    // override must set the window *below* `ntot`, which `max(ntot, n)` could never do. Test-only (no
    // CLI flag); production leaves it `None`, so the carry is unchanged.
    pub bound_flip_abandon_floor: Option<u64>,
    /// **alpha cross-check tolerance override** (test seam, same shape as
    /// [`dual_bland_iters`](Self::dual_bland_iters)). `None` (the default) uses
    /// `NUMERICAL_TROUBLE_TOL` (the same relative tolerance HiGHS holds its own alpha cross-check to,
    /// 1e-7). The non-vacuity gate
    /// sets a **negative** tolerance, which makes the multiply-form predicate
    /// `||α_col|−|α_row|| > tol·min` fire on every post-eta pivot deterministically (no
    /// round-off lottery on a tiny fixture) — proving the cross-check is wired without waiting
    /// for genuine drift. Test-only (no CLI flag); production leaves it `None`.
    pub drift_alpha_tol: Option<f64>,
    /// **synthetic phase-1 stall-budget cap override** (test seam, same shape as
    /// [`bound_flip_abandon_floor`](Self::bound_flip_abandon_floor)). `None` (the default) uses the
    /// shipped `PHASE1_STALL_CAP`. `Some(n)` caps the budget at exactly `n` while
    /// [`Options::phase1_stall_budget`] is armed, which is what makes the abandon reachable in a
    /// test: the shipped 64 never fires on a healthy solve *by construction* (a healthy solve's
    /// high-water stall is 1), so a test that waits for the production cap asserts nothing.
    /// `Some(1)` abandons on the synthetic loop's first attempt on any instance. Test-only (no CLI
    /// flag); production leaves it `None`.
    // **synthetic phase-1 stall-budget cap override** (test seam, same shape as
    // [`bound_flip_abandon_floor`](Self::bound_flip_abandon_floor)). `None` (the default) uses the
    // shipped `PHASE1_STALL_CAP`. `Some(n)` caps the budget at exactly `n` while
    // [`Options::phase1_stall_budget`] is armed, which is what makes the abandon reachable in a
    // gate: the shipped 64 never fires on a healthy solve *by construction* (every measured
    // healthy cell's high-water stall is 1), so a gate that waits for the production cap asserts
    // nothing. `Some(1)` abandons on the synthetic loop's first attempt on any instance. Test-only
    // (no CLI flag); production leaves it `None`, so the carry is unchanged.
    pub phase1_stall_cap: Option<u64>,
    /// **pace-check constants override** (test seam, same shape as
    /// [`phase1_stall_cap`](Self::phase1_stall_cap)). `None` (the default) uses the shipped
    /// `(PACE_CHECK_PERIOD, PACE_CHECK_WARMUP, PACE_CHECK_WINDOW)` = `(100, 1000, 1000)` constants,
    /// which a tiny CI fixture (post-handoff grind ~55 pivots) can never reach. `Some((period,
    /// warmup, window))` substitutes all three while
    /// [`Options::phase1_pace_check`](super::Options::phase1_pace_check) is armed, making the trip
    /// reachable on a small degenerate LP whose flat primal-infeasibility count (rate ≤ 0) fires
    /// the projection rule at the first judged sample. Test-only (no CLI flag); production leaves
    /// it `None`.
    // **pace-check constants override** (test seam, same shape as
    // [`phase1_stall_cap`](Self::phase1_stall_cap)). `None` (the default) uses the shipped
    // `(PACE_CHECK_PERIOD, PACE_CHECK_WARMUP, PACE_CHECK_WINDOW)` = `(100, 1000, 1000)`
    // constants, which a tiny CI fixture (post-handoff grind ~55 pivots) can never reach.
    // `Some((period, warmup, window))` substitutes all three while
    // [`Options::phase1_pace_check`](super::Options::phase1_pace_check) is armed, making the trip
    // reachable on a small degenerate LP whose flat primal-infeasibility count (rate ≤ 0) fires
    // the projection rule at the first judged sample. Test-only (no CLI flag); production leaves
    // it `None`, so the carry is unchanged.
    pub pace_check_consts: Option<(u64, u64, u64)>,
}

/// Tunables for a solve. Numeric defaults follow the no-invented-numbers rule
/// (soundness and exactness come before speed: a number is never invented to make a solve faster)
/// and are documented where chosen.
///
/// **Pluggability Phase 1.** The dual simplex's tuning options live in the strategy configs they
/// belong to — [`DualConfig`] (on [`dual`](Self::dual)) for the dual pricer / ratio test /
/// positive-edge / perturbation, and [`DebugSeams`] (on [`debug`](Self::debug)) for the test-only
/// budgets. This bag now carries only the shared numerics + resource limits, the coarse structural
/// selectors, and those nested config holders, plus the factorization options the driver applies
/// at construction (`u_back_column_scatter`, the update scheme, the sampled density observation).
// **Pluggability Phase 1.** The dual carry's tuning levers live in the strategy configs they
// belong to — [`DualConfig`] (on [`dual`](Self::dual)) for the dual pricer / ratio test / positive-edge
// / perturbation, and [`DebugSeams`] (on [`debug`](Self::debug)) for the test-only budgets. This bag
// now carries only the shared numerics + resource limits, the coarse structural selectors, and those
// nested config holders, plus the factorization options the driver applies at construction
// (`u_back_column_scatter`, the update scheme, the sampled density observation).
#[derive(Debug, Clone)]
pub struct Options {
    /// Primal feasibility tolerance `ε_feas`.
    pub feasibility_tol: f64,
    /// Optimality (reduced-cost) tolerance.
    pub optimality_tol: f64,
    /// Hard cap on simplex iterations before returning [`crate::lp::Status::IterationLimit`].
    /// It reads [`Solution::iters`](crate::lp::Solution::iters), which restarts when an abandoned
    /// bound-flip phase 1 is retried through the cost-shifting phase 1, so the retry gets the whole
    /// cap; [`Solution::iters_total`](crate::lp::Solution::iters_total) counts both attempts.
    pub max_iters: u64,
    /// Wall-clock cap on a solve, in seconds; `None` (the default) means no time limit. Checked at
    /// the top of every simplex loop alongside [`max_iters`](Options::max_iters); exceeding it exits
    /// with [`crate::lp::Status::IterationLimit`] — the same "resource cap hit, no answer" contract as
    /// the iteration cap, never a false Optimal/Infeasible. The benchmark guard rail: a
    /// non-converging solve fails fast instead of grinding toward the 1M-iteration cap. Any value
    /// is accepted ([`crate::lp::deadline::time_limit`]): NaN, `+∞` and a limit too far ahead for the
    /// clock are no limit, and a negative limit is zero seconds.
    pub time_limit: Option<f64>,
    /// Which simplex driver runs the solve (primal / dual). Defaults to [`Driver::Dual`];
    /// [`Driver::Primal`] stays reachable through the same selector
    /// (ADR 0002 (Pluggable strategies)).
    // Which simplex driver runs the solve (primal / dual). Defaults to [`Driver::Dual`], which is
    // the shipped carry; [`Driver::Primal`] stays reachable through the same selector
    // (ADR 0002 (Pluggable strategies)) as the other arm.
    pub driver: Driver,
    /// Which dual leaving-row (edge-weight) rule the [`Driver::Dual`] loop uses. Defaults to
    /// [`EdgeWeightMode::DualSteepestEdge`]; [`EdgeWeightMode::DualDantzig`] is the earlier rule,
    /// kept selectable. **Ignored by the primal driver** (ADR 0002 (Pluggable strategies), behind
    /// the dual's own seam).
    // Which dual leaving-row (edge-weight) rule the [`Driver::Dual`] loop uses. Defaults to
    // [`EdgeWeightMode::DualSteepestEdge`], the shipped carry; [`EdgeWeightMode::DualDantzig`] is
    // the pre-flip arm, kept as the A arm of a re-race. **Ignored by the primal driver**
    // (ADR 0002 (Pluggable strategies), behind the dual's own seam).
    pub edge_weight: EdgeWeightMode,
    /// The dual pricer, as a component built for each solve; when set it takes the place of
    /// [`edge_weight`](Self::edge_weight). One of the loop's own pricers
    /// ([`DualSteepestEdge`](crate::lp::DualSteepestEdge), [`DualDevex`](crate::lp::DualDevex),
    /// [`DualDantzig`](crate::lp::DualDantzig)) runs inline exactly as its `edge_weight` value would;
    /// any other is called through the [`DualPricer`](crate::lp::DualPricer) interface. `None` (the
    /// default) leaves the choice to `edge_weight`.
    pub dual_pricer: Option<crate::lp::dual_pricing::DualPricerFactory>,
    /// The primal loops' entering-variable rule, as a component built for each solve; when set it
    /// takes the place of the default [`Devex`](crate::lp::Devex) in every primal loop: the
    /// primal simplex, the cleanup after the dual, and the warm re-solves. `None` (the default)
    /// runs Devex.
    pub primal_pricer: Option<crate::lp::pricing::PrimalPricerFactory>,
    /// The primal loops' ratio test, as a component built for each solve; when set it takes the
    /// place of [`primal_ratio_test`](Self::primal_ratio_test). `None` (the default) leaves the
    /// choice to `primal_ratio_test`.
    pub primal_ratio_rule: Option<crate::lp::ratio_test::RatioTestFactory>,
    /// **Which pricer a warm child re-solved on the persistent handle uses** ([`ReoptEdgeWeight`]).
    /// Defaults to [`ReoptEdgeWeight::Inherit`] — the parent's steepest-edge weights (ADR 0093: a
    /// warm child inherits its parent's steepest-edge weights, re-established exactly on a restored
    /// entry). `Devex` is the off-switch —
    /// ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s fresh
    /// Devex framework on every child; `Auto` starts a child on Devex only when the parent's
    /// τ-density sensor read steepest-edge's `τ = B⁻¹ρ` solve dense. Selected by
    /// `lp.simplex.dive.edge_weight`.
    // **Which pricer a warm child re-solved on the persistent handle uses** ([`ReoptEdgeWeight`]).
    // Defaults to [`ReoptEdgeWeight::Inherit`] — the parent's steepest-edge weights, the field's
    // rule (ADR 0093: a warm child inherits its parent's steepest-edge weights, re-established
    // exactly on a restored entry). `Devex` is the off-switch — ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s fresh Devex framework
    // on every child; `Auto` starts a child on Devex only when the parent's τ-density sensor read
    // steepest-edge's `τ = B⁻¹ρ` solve dense (a refused race arm, kept for the read). Selected by
    // `lp.simplex.dive.edge_weight`.
    pub reopt_edge_weight: ReoptEdgeWeight,
    /// **The primal driver prices from maintained reduced costs.** Off (the default): every primal
    /// pricing call BTRANs `y`, recomputes every nonbasic reduced cost over the column store, and
    /// Devex takes a second BTRAN for its pivot row — three passes the size of the model, per
    /// pivot. On: the reduced costs are kept current from the pivot row the pricer already forms
    /// (`d_j −= d_q · α'_j` over the row's support), the pricer reads an infeasibility list fed by
    /// that update instead of scanning every column, and the weights update over the same support;
    /// a refactorization refreshes the costs from scratch. The entering choice is the same rule on
    /// the same numbers up to roundoff, so the path moves only where a maintained cost and a
    /// recomputed one disagree at the tolerance. Default off: the cost-shift phase 1's primal
    /// cleanup runs on the default path, and the small-basis child (`reopt_dual_form`) turns this
    /// on for its own solves, where the model is wide and the three passes are the pivot.
    // **The primal driver prices from maintained reduced costs.** Off (the carry): every
    // primal pricing call BTRANs `y`, recomputes every nonbasic reduced cost over the column
    // store, and Devex takes a second BTRAN for its pivot row — three passes the size of the
    // model, per pivot. On: the reduced costs are kept current from the pivot row the pricer
    // already forms (`d_j −= d_q · α'_j` over the row's support), the pricer reads an
    // infeasibility list fed by that update instead of scanning every column, and the weights
    // update over the same support; a refactorization refreshes the costs from scratch. The
    // entering choice is the same rule on the same numbers up to roundoff, so the path moves
    // only where a maintained cost and a recomputed one disagree at the tolerance. Default off:
    // the cost-shift phase 1's primal cleanup runs on the carry's path, and the small-basis child
    // (`reopt_dual_form`) turns this on for its own solves, where the model is wide and the
    // three passes are the pivot.
    pub primal_price_maintained: bool,
    /// **The primal driver's long-step ratio test.** Off (the default): the exact minimum-ratio
    /// test, the first basic variable to reach a bound leaves. On, with the `±` column pairs the
    /// caller hands the solver (`Solver::set_primal_pairs`): a basic member of a pair driven to
    /// zero hands its row to its partner and the step continues, as long as the objective's slope
    /// along the edge stays improving — the slope drops by the pair's width times the row's rate at
    /// each such breakpoint — and the variable that leaves is the one at whose breakpoint the slope
    /// would turn. On the dual form the pairs are `z⁺_j`/`z⁻_j` and this is the mirror of the
    /// bound-flipping dual ratio test on the primal: one pivot in place of a pivot per boxed column
    /// crossed. Default off; the small-basis child arms it (`reopt_dual_long_step`).
    // **The primal driver's long-step ratio test.** Off (the carry): the exact minimum-ratio
    // test, the first basic variable to reach a bound leaves. On, with the `±` column pairs the
    // caller hands the solver (`Solver::set_primal_pairs`): a basic member of a pair driven to
    // zero hands its row to its partner and the step continues, as long as the objective's slope
    // along the edge stays improving — the slope drops by the pair's width times the row's rate
    // at each such breakpoint — and the variable that leaves is the one at whose breakpoint the
    // slope would turn. On the dual form the pairs are `z⁺_j`/`z⁻_j` and this is the mirror of
    // the bound-flipping dual ratio test on the primal: one pivot in place of a pivot per boxed
    // column crossed. Default off; the small-basis child arms it (`reopt_dual_long_step`).
    pub primal_long_step: bool,
    /// **The primal pricer inherits its weights across a handle's solves.** Off (the default):
    /// every primal phase 2 starts Devex on a unit reference frame. On: a solve persisted on the
    /// same statement starts from the weights the previous solve left (`Pricing::take_weights` /
    /// `restore_weights`); a restored statement still starts from a unit frame, whose weights
    /// described another basis. The mirror of the shipped child's inherited steepest-edge weights
    /// (ADR 0093 — a warm child inherits its parent's steepest-edge weights), for the small-basis
    /// child (`reopt_dual_inherit_weights`). Default off.
    // **The primal pricer inherits its weights across a handle's solves.** Off (the carry): every
    // primal phase 2 starts Devex on a unit reference frame. On: a solve persisted on the same
    // statement starts from the weights the previous solve left (`Pricing::take_weights` /
    // `restore_weights`); a restored statement still starts from a unit frame, whose weights
    // described another basis. The mirror of the shipped child's inherited steepest-edge weights
    // (ADR 0093 — a warm child inherits its parent's steepest-edge weights), for the small-basis
    // child (`reopt_dual_inherit_weights`). Default off.
    pub primal_inherit_weights: bool,
    /// **The primal driver's right-hand-side perturbation**, as its base magnitude: `0.0` (the
    /// default) is off. On, the primal phase 2 perturbs each row's right-hand side at entry by `(1 + r)
    /// · (|rhs| + 1) · base`, `r` uniform on `[0, 1)` from the solver's own generator, signed
    /// toward the side its basic variable is feasible on and only where that basic variable is one
    /// of a `±` pair (`set_primal_pairs`), so the point stays feasible and the degenerate
    /// zero-valued basics move off their bound; gated like the default cost perturbation (declined
    /// when the dual infeasibilities are few and small); stripped at optimality, the point
    /// recomputed and cleaned up by phase 1 and phase 2 on the true right-hand sides. On the dual
    /// form this is the default cost perturbation seen from the other side. The small-basis child
    /// hands the base computed from the primal (`reopt_dual_perturb`).
    // **The primal driver's right-hand-side perturbation**, as its base magnitude: `0.0` (the
    // carry) is off. On, the primal phase 2 perturbs each row's right-hand side at entry by
    // `(1 + r) · (|rhs| + 1) · base`, `r` uniform on `[0, 1)` from the carry's own generator,
    // signed toward the side its basic variable is feasible on and only where that basic variable
    // is one of a `±` pair (`set_primal_pairs`), so the point stays feasible and the degenerate
    // zero-valued basics move off their bound; gated like the carry's cost perturbation (declined
    // when the dual infeasibilities are few and small); stripped at optimality, the point
    // recomputed and cleaned up by phase 1 and phase 2 on the true right-hand sides. On the dual
    // form this is the carry's cost perturbation seen from the other side. The small-basis child
    // hands the base computed from the primal (`reopt_dual_perturb`).
    pub primal_rhs_perturb_base: f64,
    /// **The primal simplex widens its basic bounds at phase-2 entry.** On (the default): the
    /// standalone primal widens every basic variable's finite bounds by a small random amount
    /// when phase 2 starts, so a degenerate vertex gives the ratio test a strict step from the
    /// first pivot, as the bound perturbation of other primal simplex codes does by default. Off:
    /// it widens them only once it stalls at a degenerate vertex (as many zero steps in a row as
    /// the basis has rows). Either way the true bounds come back once pricing finds no entering
    /// variable, and a point outside them goes through phase 1. The dual's primal cleanup is not
    /// affected.
    pub primal_perturb_at_entry: bool,
    /// **Exact primal steepest-edge pricing** in the maintained primal loop. Off (the default): the
    /// pricer's own frame (Devex). On: the entering variable is chosen by `d_k² / γ_k` with `γ_k`
    /// maintained exactly by the Forrest–Goldfarb recurrence — the pivot row already formed, one
    /// extra BTRAN of the entering column and a dot product per touched column — from the weights
    /// the caller seeds (`Solver::set_primal_pse_weights`) or from 1. The norm is the full `1 +
    /// ‖B⁻¹a_k‖²` unless the caller restricts the frame (`Solver::set_primal_pse_mask`): the
    /// small-basis child restricts it to the basic positions the dual form's `y` columns hold,
    /// which makes `γ_k` the primal's dual steepest-edge weight of the row the column's counterpart
    /// is basic in — the shipped child's pricer, seen from the other side
    /// (ADR 0093 (a warm child inherits its parent's steepest-edge weights)). Default off; the
    /// child arms it (`reopt_dual_steepest_edge`).
    // **Exact primal steepest-edge pricing** in the maintained primal loop. Off (the carry): the
    // pricer's own frame (Devex). On: the entering variable is chosen by `d_k² / γ_k` with `γ_k`
    // maintained exactly by the Forrest–Goldfarb recurrence — the pivot row already formed, one
    // extra BTRAN of the entering column and a dot product per touched column — from the weights
    // the caller seeds (`Solver::set_primal_pse_weights`) or from 1. The norm is the full
    // `1 + ‖B⁻¹a_k‖²` unless the caller restricts the frame (`Solver::set_primal_pse_mask`): the
    // small-basis child restricts it to the basic positions the dual form's `y` columns hold,
    // which makes `γ_k` the primal's dual steepest-edge weight of the row the column's
    // counterpart is basic in — the shipped child's pricer, seen from the other side (ADR 0093
    // (a warm child inherits its parent's steepest-edge weights)).
    // Default off; the child arms it (`reopt_dual_steepest_edge`).
    pub primal_steepest_edge: bool,
    /// **The form a warm child on the persistent handle is re-solved in** ([`ReoptDualForm`]).
    /// Defaults to [`ReoptDualForm::Auto`] — the route
    /// (ADR 0105 (a warm child on a tall model is raced onto the dual form)): on a model with more
    /// rows than columns the dive's first child is raced on both forms and the winner takes the
    /// dive; `Off` is the shipped child on the model as given, `On` the small-basis child
    /// unconditionally — the parent's basis carried onto the model's LP dual and the child a primal
    /// simplex phase 2 on a basis of `n` rows. Selected by `lp.simplex.dive.dual_form.mode`.
    // **The form a warm child on the persistent handle is re-solved in** ([`ReoptDualForm`]).
    // Defaults to [`ReoptDualForm::Auto`] — the route (ADR 0105 (a warm child on a tall model is
    // raced onto the dual form)): on a model with more rows than columns the dive's first child
    // is raced on both forms and the winner takes the dive; `Off` is the shipped child on the
    // model as given, `On` the small-basis child unconditionally — the parent's basis carried
    // onto the model's LP dual and the child a primal simplex phase 2 on a basis of `n` rows (the
    // mechanism SoPlex's row representation and GLOP's dualizer win the tall cells with). The
    // Tempo ABBA of `auto` against the carry read 0.9300 (node leg 0.8424); selected by
    // `lp.simplex.dive.dual_form.mode`.
    pub reopt_dual_form: ReoptDualForm,
    /// **Whether the small-basis child runs the long-step ratio test** over its `z±` pairs
    /// ([`primal_long_step`](Self::primal_long_step)). Default on; `off` is the read of what the
    /// long step is worth. Inert unless [`reopt_dual_form`](Self::reopt_dual_form) is on.
    pub reopt_dual_long_step: bool,
    /// **Whether the small-basis child inherits its Devex frame across the dive**
    /// ([`primal_inherit_weights`](Self::primal_inherit_weights)). Default on; `off` is the read
    /// of what the inherited frame is worth. Inert unless [`reopt_dual_form`](Self::reopt_dual_form)
    /// is on.
    pub reopt_dual_inherit_weights: bool,
    /// **Whether the small-basis child perturbs its dual form's right-hand sides at entry** (the
    /// mirror of the default warm-entry cost perturbation,
    /// [`primal_rhs_perturb_base`](Self::primal_rhs_perturb_base)). Default on. Inert unless
    /// [`reopt_dual_form`](Self::reopt_dual_form) is on.
    // **Whether the small-basis child perturbs its dual form's right-hand sides at entry** (the
    // mirror of the carry's warm-entry cost perturbation,
    // [`primal_rhs_perturb_base`](Self::primal_rhs_perturb_base)). Default on; `off` is the read
    // of what it is worth. Inert unless [`reopt_dual_form`](Self::reopt_dual_form) is on.
    pub reopt_dual_perturb: bool,
    /// **Whether the small-basis child prices on the mirror of the shipped child's dual steepest
    /// edge** ([`primal_steepest_edge`](Self::primal_steepest_edge) on the restricted frame),
    /// seeded from the root's dual steepest-edge weights. Default **off**; the child otherwise
    /// prices on the inherited Devex frame. Inert unless [`reopt_dual_form`](Self::reopt_dual_form)
    /// is on.
    // **Whether the small-basis child prices on the mirror of the shipped child's dual
    // steepest edge** ([`primal_steepest_edge`](Self::primal_steepest_edge) on the restricted
    // frame), seeded from the root's dual steepest-edge weights. Default **off**: the full-norm
    // frame was refused at rung 0 on the three tall dives (10% fewer pivots on sorrell3, 30–60%
    // more on istanbul-no-cutoff and rahue, a costlier pivot everywhere; the 2026-09-18
    // small-basis-child experiment); the restricted frame, its re-race, halves sorrell3 (0.3 s
    // against Devex's 0.6) and loses istanbul-no-cutoff and rahue on wall, so it stays a race
    // arm; reading its ratio test under the shipped dual ratio test's own rules does not bring
    // its pivots to the shipped child's (the loops part on the leaving choice, where the two keep
    // their weights differently). The child otherwise prices on the inherited Devex frame. Inert
    // unless [`reopt_dual_form`](Self::reopt_dual_form) is on.
    pub reopt_dual_steepest_edge: bool,
    /// **Whether the mirror's frame starts from unit weights** instead of the root's dual
    /// steepest-edge weights — the projected steepest edge of Forrest and Goldfarb (1992), whose
    /// reference frame is the first child's basis. The root's weights are the exact seed only
    /// when the root and the children solve the same coordinates; the dive solves its root on
    /// the scaled model and its children on the model as given, so where the scaler fired the
    /// root's weights are a frame of their own. Default **off** (the root's weights). Inert
    /// unless [`reopt_dual_steepest_edge`](Self::reopt_dual_steepest_edge) is on.
    pub reopt_dual_steepest_unit_seed: bool,
    /// **The warm child's pivot budget** on the persistent handle. When set, a child priced on a
    /// fresh Devex framework ([`ReoptEdgeWeight::Devex`]) is given a pivot budget equal to the
    /// **root solve's own pivot count** (`LpReopt::set_root_pivots`); a child that spends it has
    /// left the warm regime — it is aborted and the same node is re-entered from the parent's basis
    /// on exact steepest-edge weights, and the handle prices every later child on steepest-edge. No
    /// fitted constant: the bar is 1× the root's pivots. `Solution:: reopt_budget_abort` records
    /// the abort and the pivots it discarded. Off by default; selected by
    /// `lp.simplex.dive.pivot_budget`.
    // **The warm child's pivot budget** on the persistent handle. When set, a child priced on a
    // fresh Devex framework ([`ReoptEdgeWeight::Devex`]) is given a pivot budget equal to the
    // **root solve's own pivot count** (`LpReopt::set_root_pivots`); a child that spends it has
    // left the warm regime — it is aborted and the same node is re-entered from the parent's
    // basis on exact steepest-edge weights, and the handle prices every later child on
    // steepest-edge. No fitted constant: the bar is 1× the root's pivots. `Solution::
    // reopt_budget_abort` records the abort and the pivots it discarded. Off by default until
    // the Tempo ABBA decides; selected by `lp.simplex.dive.pivot_budget`.
    pub reopt_pivot_budget: bool,
    /// **How much of the root's pivot count the warm child's budget is** — the budget is
    /// `ceil(ratio x root_pivots)`, so `1.0` is one whole root and `0.0` aborts the first Devex
    /// child outright (the dive prices steepest-edge from its second node on). Read only when
    /// `reopt_pivot_budget` is on.
    ///
    /// The budget buys one thing: the *discovery* that a child has left the warm regime. Paying a
    /// whole root for it can make that discovery cost most of the child's time. Scaling the budget
    /// down cuts the discovery; scaling it too far aborts children that would have concluded on
    /// Devex and latches the rest of the dive onto steepest-edge, so the value is two-sided and
    /// must be fitted.
    ///
    /// Selected by `lp.simplex.dive.pivot_budget`.
    // The budget buys one thing: the *discovery* that a child has left the warm regime. Paying a
    // whole root for it is what braked the lever's first measurable read — on the redrawn node
    // leg's deepest dive the abort fired on one child, and 81% of that child's wall was the
    // budget it spent proving the point. Scaling the budget down cuts the discovery; scaling it
    // too far aborts children that would have concluded on Devex and latches the rest of the
    // dive onto steepest-edge, so the value is two-sided and fitted on the forge corpus
    // (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate): the benchmark suites are the test set, never the instrument).
    pub reopt_pivot_budget_ratio: f64,
    /// **The warm child's root restart** on the persistent handle. When set, a steepest-edge child
    /// after the dive's first is given the **root solve's own pivot count**
    /// (`LpReopt::set_root_pivots`) as its pivot budget. A child that spends it without
    /// concluding is paused, the **root's** optimal basis is entered on a second solver under the
    /// same node bounds, and the child goes on from whichever point is closer to feasible (the sum
    /// of primal infeasibilities): from the root's basis, on exact steepest-edge weights for it,
    /// or from where it paused, resumed in place. A child that has spent a cold solve's pivots
    /// may have lost what its parent's vertex gave it, and the root's vertex is the one point of
    /// the dive that did not come out of the chain; the comparison keeps the child where the root
    /// would start it further away. No fitted constant: the bar is 1× the root's pivots, the unit
    /// [`reopt_pivot_budget`](Self::reopt_pivot_budget) uses. `Solution::reopt_root_restart`
    /// records the restart and the pivots it discarded. **On by default** (ADR 0223 (a long warm
    /// child restarts from the root's basis where it starts closer)); `false` is the off-switch,
    /// `lp.simplex.dive.root_restart = "off"`. Inert on a handle never told the root's
    /// pivot count.
    // **The warm child's root restart** on the persistent handle. When set, a steepest-edge
    // child after the dive's first is given the root solve's own pivot count as its pivot
    // budget; a child that spends it is paused, and goes on from the root's optimal basis when
    // that starts closer to feasible than the paused child stands, resumed in place otherwise.
    // No fitted constant: the bar is 1× the root's pivots, the unit the Devex child's budget
    // uses, and the choice compares one measure on two points. On by default (ADR 0223 (a long
    // warm child restarts from the root's basis where it starts closer)); `false` is the
    // off-switch.
    pub reopt_root_restart: bool,
    /// **The warm child's τ-cost guard** on the persistent handle. A child priced on its parent's
    /// inherited steepest-edge weights ([`ReoptEdgeWeight::Inherit`]) watches what its `τ = B⁻¹ρ`
    /// solve costs — the abandonment switch's per-role density sensor and criterion, the field's
    /// own affordability test — and once the criterion has held on more than the switch's
    /// fraction of the pivots evaluated after [`reopt_tau_guard_min_pivots`](Self::reopt_tau_guard_min_pivots),
    /// the child stops ([`StopReason::TauCostAbort`](crate::lp::StopReason::TauCostAbort)) and the
    /// handle re-enters the same node from the parent's basis on a fresh Devex framework, pricing
    /// every later child of the dive on Devex. This is what makes inheriting the weights safe
    /// where steepest-edge's extra solve is dense (a tall, slack-heavy basis — neos-1122047's
    /// child: 0.54 ms of a 1.45 ms pivot) without giving up the inherited weights everywhere
    /// else. `Solution::reopt_tau_abort` records the abort and the pivots it discarded. Read only
    /// on a steepest-edge child the handle has not latched; selected by `lp.simplex.dive.tau_guard`.
    ///
    /// **Off by default.** No density criterion separates the dives this guard helps from the dives
    /// where inherited weights are faster: what separates them is the path Devex would take, which
    /// no sensor reads before the fact.
    // **Off by default — a race arm, not the carry.** Measured per node on the fourteen Tempo
    // node seats and the eight cells ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework) was decided on, no density criterion separates the
    // dive it exists for from the dives inheritance wins: `neos-1122047`'s long child reads
    // τ 0.34 on a 57k-row basis and the field's ratio term does not clear its bar there
    // (74 against 1000, the PRICE row in the denominator), while the absolute term fires on
    // every large dive that inheritance wins by 2–5× (`rmatr200-p5` τ 0.45, `sorrell3`
    // 0.25, `neos-4300652-rahue` 0.50) and the ratio term fires on `neos-4300652-rahue`'s and
    // `istanbul-no-cutoff`'s children. What separates them is the path Devex would take, which
    // no sensor reads before the fact. The 2.3× on `neos-1122047` is the τ FTRAN's own per-entry
    // cost on a 57k-row basis — a kernel debt, filed — not a pricer decision.
    pub reopt_tau_guard: bool,
    /// **The τ-cost guard's settle**: evaluated pivots the guard waits for before it reads the
    /// costly fraction. Defaults to [`REOPT_TAU_GUARD_MIN_PIVOTS`]. Read only when
    /// [`reopt_tau_guard`](Self::reopt_tau_guard) is on.
    pub reopt_tau_guard_min_pivots: u64,
    /// How the [`Driver::Dual`] reaches dual feasibility from a cold root (its phase 1). Defaults to
    /// [`DualPhase1Mode::BoundFlip`], the structural fix that eliminates the post-handoff primal
    /// cleanup; [`DualPhase1Mode::CostShift`] is the pre-flip arm. **Ignored by the primal driver**
    /// and by a warm-started dual root (already dual-feasible — no phase 1 runs). Both reachable
    /// through this seam (ADR 0002 (Pluggable strategies)).
    pub dual_phase1: DualPhase1Mode,
    /// How aggressively [`DualPhase1Mode::BoundFlip`] abandons a degenerate-grinding post-handoff
    /// loop to the cost-shift fallback. Defaults to [`Phase1Strategy::Adaptive`] (`max(ntot, 5000)`
    /// window); [`Phase1Strategy::Conservative`] (`max(ntot, 20000)`) is still selectable.
    /// **Ignored** unless `dual_phase1 == BoundFlip`, by the primal driver, and by a warm-started
    /// dual root. The [`DebugSeams::bound_flip_abandon_floor`] test seam, when `Some`, overrides
    /// this policy with an exact window.
    // How aggressively [`DualPhase1Mode::BoundFlip`] abandons a degenerate-grinding post-handoff loop to
    // the cost-shift fallback. Defaults to [`Phase1Strategy::Adaptive`]
    // (`max(ntot, 5000)` window — promoted to the default on the Sprint cross-section ABBA);
    // [`Phase1Strategy::Conservative`] (`max(ntot, 20000)`) is the pre-carry behaviour, still
    // selectable. **Ignored** unless `dual_phase1 == BoundFlip`, by the primal driver, and by a
    // warm-started dual root. The [`DebugSeams::bound_flip_abandon_floor`] test seam, when `Some`,
    // overrides this policy with an exact window.
    pub boundflip_pace: Phase1Strategy,
    /// The **dual driver's strategy config** — the dual pricer ([`DseConfig`]), ratio test
    /// ([`DualRatioConfig`]), positive-edge decorator ([`PositiveEdgeConfig`]), and phase-2
    /// cost-perturbation. Nested by owner (pluggability Phase 1); read only by the [`Driver::Dual`]
    /// loop. Defaults to the shipped default ([`DualConfig::default`]).
    // The **dual driver's strategy config** — the dual pricer ([`DseConfig`]), ratio test
    // ([`DualRatioConfig`]), positive-edge decorator ([`PositiveEdgeConfig`]), and phase-2
    // cost-perturbation. Nested by owner (pluggability Phase 1); read only by the
    // [`Driver::Dual`] loop. Defaults to the shipped carry arm ([`DualConfig::default`]).
    pub dual: DualConfig,
    /// **column-scatter U-back-solve.** When `true`, the dense FTRAN U-back-solve runs as a
    /// column-elimination scatter instead of the shipped row dot-product. **Default `false`**
    /// (opt-in, ADR 0002 (Pluggable strategies)): not bit-identical — the column-major accumulation
    /// reassociates the U-solve sum (≤1ulp/step) and can flip a ratio-test tie (a
    /// different-but-valid vertex, same optimum;
    /// REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    /// Affects only [`SparseLu`]; ignored by the dense-inverse oracle. The driver applies it at
    /// construction, like the update scheme; the settings a caller gives the factorization itself
    /// are its construction config.
    // **column-scatter U-back-solve.** When `true`, the dense FTRAN U-back-solve runs as a
    // column-elimination scatter (the same shape HiGHS's own FTRAN U-solve uses) instead of the shipped row dot-product.
    // **Default `false`** (opt-in, ADR 0002 (Pluggable strategies)): NOT bit-identical — the column-major accumulation
    // reassociates the U-solve sum (≤1ulp/step) and can flip a ratio-test tie (a different-but-valid
    // vertex, same optimum; REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)), so it stays a measure-first, oracle-gated lever until
    // proven a net wall win. Affects only [`SparseLu`]; ignored by the dense-inverse oracle. The
    // driver applies it at construction, like the update scheme, and `carry_identity_is_pinned`
    // pins it here; the settings a caller gives the factorization itself are its construction
    // config, pinned beside it.
    pub u_back_column_scatter: bool,
    /// **append FT-update scheme** (dual-store phase 3). When `true`, [`SparseLu`] uses this scheme
    /// in place of the default bump retriangularization: per pivot, delete the pivotal row/column
    /// from the U stores, append the spike column at the end of the pivot sequence (`pivot·α` as
    /// the new pivot), and externalize the pivotal row's partial BTRAN `ρ̂ = U⁻ᵀe_p` as a
    /// product-form eta — **zero U fill per update** (retriangularization is what injects the
    /// chain-monotone U-leg fill). Swaps the update kernel and the four solves' U legs together
    /// (sequence-order scatters). **Default `false`**: not bit-identical even at a fresh factor
    /// (the scatter U legs reassociate the FP sums → a different pivot path to the same optimum,
    /// REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    /// When on, `u_back_column_scatter` is moot (the scheme's U leg is already a column scatter).
    /// Affects only [`SparseLu`]; ignored by the dense-inverse oracle.
    ///
    /// [`SparseLu`]: crate::lp::basis::SparseLu
    // **append FT-update scheme** (the same Forrest-Tomlin update HiGHS runs; dual-store phase 3, the charter's solve
    // half). When `true`, [`SparseLu`] races this scheme in place of the carry's
    // bump retriangularization: per pivot, delete the pivotal row/column from the U stores,
    // append the spike column at the end of the pivot sequence (`pivot·α` as the new pivot), and
    // externalize the pivotal row's partial BTRAN `ρ̂ = U⁻ᵀe_p` as a product-form eta — **zero U
    // fill per update** (the carry's retriangularization is what injects the
    // chain-monotone U-leg fill). Swaps the update kernel AND the four solves' U legs together
    // (sequence-order scatters — a whole-configuration race arm, ADR 0009 (Racing an approach: the build-gate vs the ship-gate)). **Default `false`**
    // (opt-in, carry sacrosanct): NOT bit-identical even at a fresh factor (the scatter U legs
    // reassociate the FP sums → a same-optimum path change, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)), so it stays a
    // measure-first, oracle-gated challenger until the chain curve flattens under it and
    // the Sprint ship-gate promotes it. When on, `u_back_column_scatter` is moot (the scheme's U leg
    // is already a column scatter). Affects only [`SparseLu`]; ignored by the dense-inverse
    // oracle.
    pub ft_scheme_append: bool,
    /// **packed FT-update scheme.** When `true`, [`SparseLu`] uses the packed scheme: the append
    /// scheme's sequence-end Forrest–Tomlin update on a column-wise U that is packed once per
    /// refactorize and only swap-deleted from or appended to, with the spike taken from the
    /// entering FTRAN's stash and the pivotal-row eta taken from the pivotal-row BTRAN's own `Uᵀ`
    /// leg — the update does no triangular solve of its own. Swaps the update kernel and the four
    /// solves' U legs together. **Default `true`** since
    /// ADR 0074 (the packed FT-update scheme is the shipped default).
    /// `lp.simplex.factorization.update.scheme = "carry"` (`ft_scheme_packed: false`) selects the
    /// bump scheme. Not bit-identical to it (column scatters reassociate), but reaches the same
    /// optimum. An explicit `ft_scheme_append` wins over this default when both are set. Affects
    /// only [`SparseLu`].
    ///
    /// [`SparseLu`]: crate::lp::basis::SparseLu
    // **packed FT-update scheme.** When `true`, [`SparseLu`] races the packed scheme: the
    // append scheme's sequence-end Forrest–Tomlin update on a column-wise U that is packed once
    // per refactorize and only swap-deleted from or appended to, with the spike taken from the
    // entering FTRAN's stash and the pivotal-row eta taken from the pivotal-row BTRAN's own `Uᵀ`
    // leg — the update does no triangular solve of its own. Swaps the update kernel AND the four
    // solves' U legs together. **Default `true`** since
    // ADR 0074 (the packed FT-update scheme is the shipped default):
    // promoted on a verified Tempo B/A 0.9340 / Sprint 0.8994, every leg
    // winning, the same optimum on every cell. `lp.simplex.factorization.update.scheme = "carry"` (`ft_scheme_packed: false`)
    // is the pre-flip carry, the A arm of any re-race. NOT bit-identical to that carry (column
    // scatters reassociate), same-optimum-gated. An explicit `ft_scheme_append` wins over this
    // default when both are set. Affects only [`SparseLu`].
    pub ft_scheme_packed: bool,
    /// **Route the BFRT bound-flip FTRAN sparsely.** The aggregate of a few flipped columns
    /// is typically very sparse, yet the exact-fit carry forced a dense `O(m)` solve and a dense
    /// `O(m)` fold; the stage measures 3.5-12.9x HiGHS's own BFRT-solve count.
    ///
    /// **Default `true`.** Unlike the paired `u_row_growth` change this is **not** bit-identical:
    /// folding over the support reassociates the sum, so a ratio-test tie can break the other way,
    /// at the same optimum. The dense route stays reachable via
    /// `lp.simplex.method.dual.ratio_test.flip_sparse = false`.
    // **Default `true` — the shipped carry since ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry)** (Sprint 0.9972 / Cruise 0.9902). Unlike
    // the paired `u_row_growth` flip this is **not** bit-identical: folding over the support
    // reassociates the sum, so a ratio-test tie can break the other way (`sctap2` 815 -> 841
    // iterations at the same objective). Every gate cell reaches the same optimum. The dense route
    // stays reachable as an A arm via `lp.simplex.method.dual.ratio_test.flip_sparse = false`.
    pub long_step_flip_sparse: bool,
    /// **Visit the entering column's SUPPORT in the DSE weight sweep instead of scanning `0..m`.**
    /// A full scan tests `alpha_i == 0.0` on every row, skipping the body but not the scan. When
    /// most entering FTRANs route sparse, the support is already computed and would otherwise be
    /// discarded.
    ///
    /// **Bit-identical**, not merely same-optimum: each row's update reads only its own
    /// `alpha_i`/`tau[i]`/`w[i]`, so there is no accumulator and visiting order cannot matter.
    /// Falls back to the scan on any pivot with no armed support.
    ///
    /// **Default `true`** since
    /// ADR 0032 (the DSE weight sweep rides the entering column's support instead of scanning `0..m`).
    /// The scanning route stays reachable via `lp.simplex.method.dual.pricing.steepest.sweep_sparse
    /// = false`.
    // **Visit the entering column's SUPPORT in the DSE weight sweep instead of scanning
    // `0..m`.** The carry scans every row and tests `alpha_i == 0.0`, skipping the body but not
    // the scan; HiGHS's own per-pivot DSE weight update rides the support. Measured dead scan:
    // 80bau3b touches 2021 entries for 33 updates (mean support/m = 0.016) and routes 98.6% of
    // its entering FTRANs sparse, so the support is already computed and was being discarded.
    //
    // **Default `true` — the shipped carry since ADR 0032 (the DSE weight sweep rides the entering column's support instead of scanning `0..m`).** Sprint 0.9967 at 40 cycles with all
    // four legs winning, Cruise 0.9933; 94-98% of the scan removed. The scanning route stays
    // reachable as an A arm via `lp.simplex.method.dual.pricing.steepest.sweep_sparse = false`.
    pub steepest_sweep_sparse: bool,
    /// **Row-wise PRICE by plain accumulation** (with or without a density-based switch to
    /// column-wise). The pivot row `α = ρᵀ[A | −I]` is formed by walking `ρ`'s support against the
    /// CSR row view and accumulating `α_j += ρ_r·a_rj` straight into the dense `α` buffer — no
    /// `(column, rank)` scatter, no per-column rank sort — with a touched bitset that yields the
    /// ascending candidate list the ratio test walks. Column-wise PRICE (every nonzero of `A`) runs
    /// only once `ρ` is denser than `PRICE_COL_DENSITY` (0.75). With the option off, the
    /// rank-ordered scatter switches to the sweep at 12.5% (`DENSITY_DEN = 8`), because the scatter
    /// costs ~8× a column-sweep visit per product. PRICE can be half or more of the pivot loop on
    /// some models, so the switch point matters.
    ///
    /// **Not bit-identical to the rank-ordered paths** — the products are summed in row order
    /// rather than the column's storage order, so tie-adjacent ratio-test picks can flip, at the
    /// same optimum. **On by default** (`true` —
    /// ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75)).
    /// `lp.simplex.method.dual.price_accumulate = false` selects the rank-ordered scatter to 12.5%
    /// and the sweep above.
    // **Row-wise PRICE by plain accumulation** (the same row-wise PRICE shape HiGHS runs, with
    // or without its density-based switch to column-wise).
    // The pivot row `α = ρᵀ[A | −I]` is formed by walking `ρ`'s support against the CSR
    // row view and accumulating `α_j += ρ_r·a_rj` straight into the dense `α` buffer — no
    // `(column, rank)` scatter, no per-column rank sort — with a touched bitset that yields the
    // ascending candidate list the ratio test walks. Column-wise PRICE (every nonzero of `A`)
    // runs only once `ρ` is denser than `PRICE_COL_DENSITY` (HiGHS's own switch point is 0.75);
    // the carry switches to it at 12.5%
    // (`DENSITY_DEN = 8`) because its rank-ordered scatter costs ~8× a column-sweep visit per
    // product, which is why that switch was measured well-set for *that* arm.
    // Measured (`iter-profile`,
    // post-ADR-0052 (the accepted leaving row's exact DSE weight feeds the recurrence)): PRICE is 59% of neos-662469's pivot loop (1405 of 5575 projections take the
    // column sweep at ~40% `ρ` density, visiting 282M entries to multiply 114M) and 50% of air05's.
    //
    // **Not bit-identical to the rank-ordered arms** — the products are summed in row order rather
    // than the column's storage order, so tie-adjacent ratio-test picks can flip; same-optimum
    // gated (Category-B). **Armed in the carry** (`true` — ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75), promoted on the Cruise
    // ship-gate 0.9241 / Sprint 0.9456, 22/22 same optimum: neos-662469 0.7738, ship08l 0.6536,
    // sctap2 0.7210, loue 0.8632, air05 0.9189; PRICE 249 → 30 µs/iter on neos-662469).
    // `lp.simplex.method.dual.price_accumulate = false` is the pre-flip carry (rank-ordered scatter to 12.5%, the sweep
    // above), the A arm of any re-race.
    pub price_accumulate: bool,
    /// **slipstream member 2 — the sparse `x_B` fold.** When `true`, the pivot-commit primal update
    /// (`x_B -= dir·t·(B⁻¹a_q)`, a declared-dense O(m) fold) rides the entering column's armed
    /// support (the core's `col_support`) instead of scanning all `m` rows, the same pattern the
    /// DSE sweep uses. Each row's update is independent (no accumulator), so visiting fewer rows
    /// cannot reassociate anything; rows off the support hold an exact `0.0` in the dense image, so
    /// the skipped operation is `x -= ±0.0` — same value, with the one documented exception that
    /// `-0.0 - (-0.0)` in the dense path rewrites a negative zero to `+0.0`, so `x`'s *bit* pattern
    /// (never its value, comparisons, pivot path, or iteration count) can differ on zero entries.
    /// Falls back to the dense fold on any pivot with no armed support (the dense FTRAN route).
    /// **Default `true`** —
    /// ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried):
    /// the fold rides `col_support`, a byproduct the entering-column FTRAN already computes, so it
    /// has no fixed per-pivot cost and no crossing to gate on.
    /// `lp.simplex.method.dual.slipstream.sparse_basic_update = "off"` restores the dense fold. Firing
    /// counter: [`Solution::xfold_sparse_folds`].
    // **slipstream member 2 — the sparse `x_B` fold.** When `true`, the pivot-commit primal
    // update (`x_B -= dir·t·(B⁻¹a_q)`, the census's `pivot_xfold` leg — a declared-dense O(m) fold,
    // 2.6→6.8% of wall across the m-ladder) rides the entering column's armed support
    // (the core's `col_support`) instead of scanning all `m` rows, the same pattern the
    // DSE sweep ships. Each row's update is independent (no accumulator), so visiting fewer rows
    // cannot reassociate anything; rows off the support hold an exact `0.0` in the dense image, so
    // the skipped operation is `x -= ±0.0` — same value, with the one documented exception that
    // `-0.0 - (-0.0)` in the dense path rewrites a negative zero to `+0.0`, so `x`'s *bit* pattern
    // (never its value, comparisons, pivot path, or iteration count) can differ on zero entries.
    // Falls back to the dense fold on any pivot with no armed support (the dense FTRAN route).
    // **Default `true`** — ADR 0088 (the sparse x_B fold is unconditional and the slipstream size
    // route is not carried): the fold rides `col_support`, a byproduct the entering-column FTRAN
    // already computes, so it has no fixed per-pivot cost and no crossing to gate on. Tempo 0.9722
    // against a null of [0.9932, 1.0062], 39/39 the same optimum at identical iteration counts.
    // `lp.simplex.method.dual.slipstream.sparse_basic_update = "off"` is the pre-flip carry. Non-vacuity observable:
    // [`Solution::xfold_sparse_folds`].
    pub slipstream_sparse_basic_update: bool,
    /// **Column-driven FT-update delete bookkeeping.** When `true`, the bump-scheme FT update drops
    /// the leaving column from the above-bump rows by enumerating the maintained column store
    /// (`u_col_adj[bump_base]`) instead of scanning every above-window row — `O(nnz leaving
    /// column)` in place of `O(nnz above-window)`, where most of the scan is wasted. The rest of
    /// the update (spike solve, bump elimination, rotation, bump row, eta) is unchanged code, and
    /// the per-row content is preserved, so the change is **byte-identical**. **Default `true`**,
    /// together with the consumption-aware adjacency guard below; it falls back to the row-driven
    /// scan when the maintained store is stale. Affects only [`SparseLu`].
    ///
    /// [`SparseLu`]: crate::lp::basis::SparseLu
    // **Column-driven FT-update delete bookkeeping.** When `true`, the carry FT update drops the
    // leaving column from the above-bump rows by enumerating the maintained column store
    // (`u_col_adj[bump_base]`) instead of scanning every above-window row — `O(nnz leaving column)`
    // in place of `O(nnz above-window)` (the sizing measured the scan 94.6–98.6% wasted). The rest
    // of the update (spike solve, bump elimination, rotation, bump row, eta) is the carry's exact
    // code, and the per-row content is preserved, so the flip is **byte-identical**. **Default
    // `true`** — promoted together with the consumption-aware adjacency guard below; it falls back
    // to the row-driven scan when the maintained store is stale. Affects only [`SparseLu`].
    pub column_driven_update: bool,
    /// **consumption-aware adjacency guard.** When `true` AND [`column_driven_update`] is on, the FT
    /// commit's patch-vs-invalidate decision uses the relaxed live-nnz guard (`window_nnz × 1.4 ≤
    /// live nnz(U)`) instead of `window_nnz × 3 ≤ arena idx.len()`. The stricter guard declines the
    /// mid-width band that is worth patching, and under the column-driven delete the store is
    /// consumed every update, so a decline forces a per-update fallback. Trades on live nnz
    /// (self-capping; the arena inflates under patching). **Default `true`**, paired with
    /// `column_driven_update`, and a **no-op unless [`column_driven_update`] is also on**. Affects only
    /// [`SparseLu`]. Read the two notes below before reasoning from this flag: on the shipped
    /// configuration it is inert.
    ///
    /// **SUPERSEDED ON THE DEFAULT PATH BY [ADR 0036 (the maintained column store is labelled by anchor, not by U-position)]** — since the anchored column store
    /// ([`column_driven_anchor`](Self::column_driven_anchor)) became the default, the FT commit's `patch_adj` has **no width
    /// term to trade**, so it never evaluates this guard at all. That makes this flag **inert** in
    /// the shipped configuration; it is live only under `lp.simplex.factorization.update.column_driven.anchor = false`, and
    /// `Solution::adj_guard_relaxed_patches` reads `0` on a default solve by construction rather
    /// than because the guard declined.
    ///
    /// **Bump scheme only.** The guard is a step of the bump-scheme FT update. Since
    /// ADR 0074 (the packed FT-update scheme is the shipped default) the default update is the
    /// packed scheme, which runs none of it, so the guard is live only under `--set
    /// lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false`
    /// (`ft_scheme_packed: false, column_driven_anchor: false`).
    ///
    /// [`column_driven_update`]: Self::column_driven_update
    // **consumption-aware adjacency guard.** When `true` AND [`column_driven_update`] is on, the
    // FT commit's patch-vs-invalidate decision uses the relaxed live-nnz guard
    // (`window_nnz × 1.4 ≤ live nnz(U)`) instead of the shipped `window_nnz × 3 ≤ arena idx.len()`.
    // The probe measured the shipped guard stale (it declines the mid-width band that is worth
    // patching), and under the column-driven delete the store is consumed every update so a decline
    // forces a per-update fallback — the mechanism of Commit B's dense-leg regression. Trades on
    // live nnz (self-capping; the arena inflates under patching). **Default `true`**, promoted as
    // the paired configuration `column_driven_update + column_driven_consumption_guard` against the carry, and
    // a **no-op unless [`column_driven_update`] is also on**. Affects only [`SparseLu`]. Read the two
    // notes below before reasoning from this flag: on the shipped configuration it is inert.
    //
    // **Carry scheme only.** The guard is a step of the carry FT update. Since
    // ADR 0074 (the packed FT-update scheme is the shipped default) the default update is the packed
    // scheme, which runs none of it, so the guard is live only under
    // `--set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false` (`ft_scheme_packed: false, column_driven_anchor: false`).
    pub column_driven_consumption_guard: bool,
    /// **The anchored column store**. When `true`, the maintained `u_col_adj` labels its per-column
    /// lists by **base row id** (*anchor*) instead of U-position, drops the sorted-order invariant,
    /// and deletes by swap-with-last. A base row id is π-invariant, so the FT commit's class-3
    /// relabel sweep — one binary-searched label rewrite per nonzero in the whole bump window — has
    /// nothing to rewrite and is deleted. With the sweep gone the patch is width-independent, so it
    /// never declines, so the store never goes cold, so the column-driven above-window pass runs on
    /// every update instead of a fraction of them.
    ///
    /// **Bit-identical when on** — the edge set and values are untouched; only the label frame and
    /// the intra-list order move, and neither reaches the arithmetic (the colscatter scatters to
    /// distinct rows; the sparse U reachability sorts `topo` before the numeric pass).
    /// **Default `true`** since ADR 0036 (the maintained column store is labelled by anchor, not by U-position);
    /// `lp.simplex.factorization.update.column_driven.anchor = false` is the sorted U-position store it replaced. Affects only [`SparseLu`].
    ///
    /// **Bump scheme only.** The store is the bump-scheme FT update's maintained column store.
    /// Since ADR 0074 (the packed FT-update scheme is the shipped default) the default update is
    /// the packed scheme, which keeps its own column-wise U, so this flag decides nothing unless
    /// `lp.simplex.factorization.update.scheme = "carry"` (`ft_scheme_packed: false`) is also set;
    /// `Solution::anchor_updates` reads `0` on a default solve by construction.
    // **The anchored column store**. When `true`, the maintained `u_col_adj` labels its
    // per-column lists by **base row id** (*anchor*) instead of U-position, drops the sorted-order
    // invariant, and deletes by swap-with-last. A base row id is π-invariant, so the FT commit's
    // class-3 relabel sweep — one binary-searched label rewrite per nonzero in the whole bump
    // window — has nothing to rewrite and is deleted. That is the lever: with the sweep gone the
    // patch is width-independent, so it never declines, so the store never goes cold, so the
    // column-driven above-window pass runs on every update instead of 19-31% of them.
    //
    // **Carry scheme only.** The store is the carry FT update's maintained column store. Since
    // ADR 0074 (the packed FT-update scheme is the shipped default) the default update is the packed
    // scheme, which keeps its own column-wise U, so this flag decides nothing unless
    // `lp.simplex.factorization.update.scheme = "carry"` (`ft_scheme_packed: false`) is also set; `Solution::anchor_updates` reads
    // `0` on a default solve by construction.
    pub column_driven_anchor: bool,
    /// **The shifted-row append rides the elimination's walk**. The FT update gathers the
    /// bump window `[s+1, t]` **twice**: the elimination visits every U-position in it and loads
    /// `spike[u_perm[k]]` there, and the shifted-row append pass then re-walks the identical
    /// positions to test that same value for one nonzero. The spike is 0.3–2.0% dense, so the second
    /// walk reads a structural zero 98%+ of the time. When `true`, the elimination records the
    /// nonzeros it is already holding and the append pass reads that list.
    ///
    /// Unlike the [`ft_spike_scan_sparse`] pair
    /// (ADR 0034 (the FT update's two remaining spike scans ride the support)), this needs **no
    /// support to be armed** — the elimination runs on every update, so it covers every update
    /// rather than only those with a stashed support. **Bit-identical when on**: elim collects in
    /// ascending U-position, which is exactly the order the window loop appends and inserts in, so
    /// `u_rows` and the class-2 adjacency inserts see the same sequence of calls with the same
    /// values.
    ///
    /// **Default `true` since [ADR 0038 (the shifted-row append rides the elimination's walk)]**;
    /// the iteration counts are unchanged. `lp.simplex.factorization.shift_in_elimination = false`
    /// restores the window gather. Affects only [`SparseLu`].
    ///
    /// **Bump scheme only.** The append pass belongs to the bump-scheme FT update's
    /// retriangularization. Since ADR 0074 (the packed FT-update scheme is the shipped default) the
    /// default update is the packed scheme, which has no such pass, so this flag decides nothing
    /// unless `lp.simplex.factorization.update.scheme = "carry"` (`ft_scheme_packed: false`) is
    /// also set.
    ///
    /// [`ft_spike_scan_sparse`]: crate::lp::basis::SparseLu::ft_spike_scan_sparse
    // Unlike the [`ft_spike_scan_sparse`] pair (ADR 0034 (the FT update's two remaining spike scans ride the support)), this needs **no support to be armed** —
    // the elimination runs on every update, so the lever's coverage is 100% rather than the sparse
    // stash's 9–86%. **Bit-identical when on**: elim collects in ascending U-position, which is
    // exactly the order the carry's window loop appends and inserts in, so `u_rows` and the class-2
    // adjacency inserts see the same sequence of calls with the same values.
    //
    // **Default `true` since [ADR 0038 (the shifted-row append rides the elimination's walk)]** — promoted on the two-tier ship-gate: Cruise **0.9936**
    // and Sprint **0.9967** against each run's own split-half A/A null, no leg reading LOSS, and
    // the iteration counts identical on all 26 cells (bit-identity leaves no pivot-path lottery in
    // the ABBA at all). The old window-gather carry is `lp.simplex.factorization.shift_in_elimination = false`.
    // Affects only [`SparseLu`].
    //
    // **Carry scheme only.** The append pass belongs to the carry FT update's bump
    // retriangularization. Since ADR 0074 (the packed FT-update scheme is the shipped default) the
    // default update is the packed scheme, which has no such pass, so this flag decides nothing
    // unless `lp.simplex.factorization.update.scheme = "carry"` (`ft_scheme_packed: false`) is also set.
    pub shift_in_elimination: bool,
    /// **index-driven dual CHUZR.** When `true`, the dual leaving-row choice scans a maintained
    /// candidate set of possibly-infeasible rows (membership fed by every x_B write's support,
    /// superset semantics, ascending scan with in-place compaction) instead of sweeping all `m`
    /// rows per call. **Byte-identical** to the sweep (same predicate, same floats, same ascending
    /// candidate order ⇒ same strict-`>` argmax) — the only question is whether the O(touched)
    /// maintenance costs less than the O(m − |set|) scan it saves. **Default `false`** (opt-in).
    /// Dual-only; the primal driver never reads it.
    // **index-driven dual CHUZR.** When `true`, the dual leaving-row choice scans a
    // maintained candidate set of possibly-infeasible rows (HiGHS's maintained candidate set shape
    // — membership fed by every x_B write's support, superset semantics, ascending scan with
    // in-place compaction) instead of sweeping all `m` rows per call. **Byte-identical** to the
    // sweep (same predicate, same floats, same ascending candidate order ⇒ same strict-`>` argmax)
    // — the flip question is purely whether the O(touched) maintenance beats the O(m − |set|) scan
    // savings on wall. **Default `false`** (opt-in, measure-first) until the Sprint ABBA verifies.
    // Dual-only; the primal driver never reads it.
    pub slipstream_candidate_set: bool,
    /// **the merit-cutoff CHUZR list.** The same approach as HiGHS's leaving-row choice on large
    /// models: instead of scoring all `m` rows every pivot (the maintained sweep) or walking every
    /// infeasible row (the candidate set of [`slipstream_candidate_set`](Self::slipstream_candidate_set)), keep a **short list
    /// of the rows whose merit `viol²/wᵢ` reaches a cutoff** — the top `max(500, 0.1%)` of the
    /// infeasible rows at the last rebuild — and scan only that. A row whose value or weight a
    /// pivot touches is re-checked against the cutoff as it changes (`O(touched)` per pivot,
    /// riding the fold's own support); when no member reaches the cutoff any more, or after a
    /// wholesale `x_B` or weight rewrite, the list is rebuilt from all rows at one sweep's cost.
    /// Fewer than `max(500, 1%)` infeasible rows keeps the cutoff at zero (the list is then the
    /// exact infeasible set); a list longer than a fifth of `m` runs the sweep until the next
    /// rebuild.
    ///
    /// **Byte-identical to the sweep.** Every row with merit at or above the cutoff is in the
    /// list (the rebuild puts it there; a touched row is re-checked before the next choice; an
    /// untouched row's merit cannot change), so a member at or above the cutoff is the global
    /// strict-`>` argmax, and ties fall to the lowest index exactly as the ascending sweep's do.
    /// The debug build re-derives the sweep's pick beside every list pick.
    ///
    /// **Default `true`** — ADR 0094 (the dual leaving-row choice reads a merit-cutoff list); the
    /// pivot paths are unchanged. `lp.simplex.method.dual.row_choice.cutoff_list = false` restores
    /// the maintained sweep it replaced; an explicit [`slipstream_candidate_set`](Self::slipstream_candidate_set) wins over it.
    /// Dual-only.
    // **Default `true`** — ADR 0094 (the dual leaving-row choice reads a merit-cutoff list):
    // promoted 2026-09-13 on a Tempo cross-section of 0.9586 presolve-on at identical pivot
    // paths on 39/39 cells. `lp.simplex.method.dual.row_choice.cutoff_list = false` reaches the maintained sweep it replaced; an explicit
    // [`slipstream_candidate_set`](Self::slipstream_candidate_set) wins over it. Dual-only.
    pub row_choice_cutoff_list: bool,
    /// **the lean merit-cutoff list** — three byte-identical changes to how the list is kept: an
    /// `x_B` epoch **refreshes** the list under its current cutoff (the gap sweep and the refill,
    /// no re-selection) and falls back to the full rebuild only when nothing reaches it; rows
    /// **tied at the cutoff** are kept lowest-index first up to the keep, never all (the sweep's
    /// tie rule is the lowest index, a touched excluded row re-enters through the dirty queue, an
    /// exhausted list rebuilds); and the positive-edge **band's** compatible rows are held in a
    /// reserve sorted by merit that the scan walks only as far as `psi` times the list's best.
    /// **Default `true`** —
    /// ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and its band in a reserve);
    /// the pivot paths are unchanged. `lp.simplex.method.dual.row_choice.lean_list = false`
    /// restores the list as ADR 0094 (the dual leaving-row choice reads a merit-cutoff list)
    /// shipped it; read only with [`row_choice_cutoff_list`](Self::row_choice_cutoff_list). Dual-only.
    // **the lean merit-cutoff list** — three byte-identical changes to how the list is kept:
    // an `x_B` epoch **refreshes** the list under its current cutoff (the gap sweep and the
    // refill, no re-selection) and falls back to the full rebuild only when nothing reaches
    // it; rows **tied at the cutoff** are kept lowest-index first up to the keep, never all
    // (the sweep's tie rule is the lowest index, a touched excluded row re-enters through the
    // dirty queue, an exhausted list rebuilds); and the positive-edge **band's** compatible rows
    // are held in a reserve sorted by merit that the scan walks only as far as `psi` times the
    // list's best. **Default `true`** — ADR 0097 (the merit-cutoff list refreshes at an epoch,
    // keeps its ties by index and its band in a reserve): promoted 2026-09-14 on a Tempo
    // cross-section of 0.9924 at identical pivot paths on 39/39 cells. `lp.simplex.method.dual.row_choice.lean_list = false`
    // reaches the list as ADR 0094 (the dual leaving-row choice reads a merit-cutoff list) shipped it; read only with
    // [`row_choice_cutoff_list`](Self::row_choice_cutoff_list). Dual-only.
    pub row_choice_lean_list: bool,
    /// **the full-scan CHUZR sweep's shape** — see [`ChuzrSweep`]. Read only when the dual
    /// leaving-row choice walks all `m` rows (the candidate set of [`slipstream_candidate_set`](Self::slipstream_candidate_set)
    /// is not engaged); the two shapes are byte-identical and differ only in speed. **Default
    /// [`ChuzrSweep::Maintained`]** —
    /// ADR 0075 (the maintained-violation CHUZR sweep is the shipped default).
    /// `lp.simplex.method.dual.row_choice.sweep = "gather"` selects the gather sweep. Not a
    /// slipstream member: naming it on the CLI does **not** pin the size route. Dual-only; the
    /// primal driver never reads it.
    // **the full-scan CHUZR sweep's shape** — see [`ChuzrSweep`]. Read only when the dual
    // leaving-row choice walks all `m` rows (the candidate set of [`slipstream_candidate_set`](Self::slipstream_candidate_set)
    // is not engaged); the two arms are byte-identical, so the flip question was wall alone.
    // **Default [`ChuzrSweep::Maintained`]** —
    // ADR 0075 (the maintained-violation CHUZR sweep is the shipped default):
    // Tempo B/A 0.9722, every leg under 1.00, iteration counts identical on all 37 cells.
    // `lp.simplex.method.dual.row_choice.sweep = "gather"` reaches the pre-flip carry. Not a slipstream
    // member: naming it on the CLI does **not** pin the size route. Dual-only; the primal
    // driver never reads it.
    pub row_choice_sweep: ChuzrSweep,
    /// **synthetic phase-1 stall budget.** When `true`, the SYNTHETIC bound-flip phase-1 loop
    /// abandons once it has made `PHASE1_STALL_CAP` consecutive pivot attempts that committed
    /// nothing, handing off to the cost-shift fallback instead of grinding.
    ///
    /// The existing `Phase1Strategy` window cannot do this for two independent reasons: it is armed
    /// AFTER the handoff so it guards a different loop, and it fires on `core.iters`, which is flat
    /// through a grind that commits zero.
    ///
    /// **Default `true`**
    /// (ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause)). It
    /// changes the answer path on models that abandon, so the test for it checks the optimum, not
    /// identical bits; on models that commit it must be byte-identical.
    /// `lp.simplex.method.dual.phase1.stall_budget = false` turns it off.
    // **Default `true`** (ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) — Sprint 0.8208, Cruise 0.8765, no leg a formal LOSS).
    // It changes the answer path on cells that abandon, so it carries a same-optimum gate, not a
    // byte-identity one; on cells that commit it must be byte-identical, which is the sharper arm.
    // `lp.simplex.method.dual.phase1.stall_budget = false` reaches the pre-flip carry.
    pub phase1_stall_budget: bool,
    /// **synthetic-seat resync.** Distinct from the pivot-loop `xb_resync_*` guard below: this fires once at phase-1 entry, not periodically during the solve. When `true`, `dual_phase1_bound_flip` recomputes
    /// `x_B` immediately after re-seating every nonbasic to synthetic value 0, instead of relying on
    /// the in-loop resync that only runs when a round flips something.
    ///
    /// Without it a zero-flip round enters the synthetic `dual_phase2` on `x_B` values computed
    /// under the **true**-bound seating while they are tested against synthetic boxes — measured at
    /// 8576 of 8580 basic variables infeasible on `mushroom-best`, violations to 19.375 against a
    /// ~1e-7 tolerance, and one attempted-never-committed pivot per infeasible row.
    ///
    /// **Default `true` since ADR 0048 (the phase-1 seat resync is the default)**. It changes the
    /// answer PATH (different `x_B` ⇒ different CHUZR choices) but not the optimum. On some models
    /// the correct `x_B` lets bound-flip phase 1 hand off to a post-handoff loop that runs into the
    /// abandon cap, so a few models get slower. `lp.simplex.method.dual.phase1.boundflip.seat_resync = false`
    /// turns it off.
    // **Default `true` since ADR 0048 (the phase-1 seat resync is the default)** (2026-08-16, the second promotion under ADR 0046 (the suite decides, not a leg or a cell; the verdict tier is the goal's)): the
    // re-race on today's carry read Cruise 0.9901 (5 cycles) and 0.9934 (12 cycles), both formal wins
    // against the run's own null, Sprint 0.9080 — fastxgemm 0.65 s → 0.23 s and csched007 0.89 carry
    // it; atrato (0.35 s → 0.69 s: the correct `x_B` lets bound-flip phase 1 hand off, and the
    // post-handoff true-bounds loop walks 8158 pivots into the abandon cap before the
    // cost-shift retry) and traininstance6 (117 → 1616 pivots) pay, filed as the loss class. It
    // changes the answer PATH (different `x_B` ⇒ different CHUZR choices), so it carries a
    // same-optimum gate rather than a byte-identity one. `lp.simplex.method.dual.phase1.boundflip.seat_resync = false` is the pre-flip
    // carry, the A arm of any re-race. Its August refusal
    // was on the node leg alone.
    pub boundflip_seat_resync: bool,
    /// **Phase 1 recomputes the reduced costs after a round strips its shifts.** The bound-flip
    /// phase 1's correct-and-resolve loop strips every recorded cost shift at the end of a
    /// synthetic-optimal round, and once more on exit, before it judges the residual at the true
    /// costs. The strip changes costs, but by default the maintained `d̄` stays marked valid. So
    /// the next round's `dual_phase2` runs on reduced costs of the stripped costs until its next
    /// from-scratch refactorize, and so does the true-bounds phase 2 after the handoff when the
    /// handoff does not perturb. Meanwhile the round's correction chooses its flips on fresh
    /// reduced costs. When `true`, a strip that changed a cost under a valid `d̄` marks it stale,
    /// and the next loop recomputes it: strip, recompute the duals from scratch, re-enter the loop.
    /// Observables: `Solution::dual_phase1_stale_entries` (loops that started on reduced costs
    /// predating a strip; `0` with the option on) and `Solution::dual_phase1_strip_recomputes` (the
    /// strips the option answered with a recompute). **Default `false`**. It changes the answer
    /// path, not the optimum.
    // **Phase 1 recomputes the reduced costs after a round strips its shifts.** The bound-flip
    // phase 1's correct-and-resolve loop strips every recorded cost shift at the end of a
    // synthetic-optimal round, and once more on exit, before it judges the residual at the true
    // costs. The strip changes costs, but the carry keeps the maintained `d̄` marked valid. So the
    // next round's `dual_phase2` runs on reduced costs of the stripped costs until its next
    // from-scratch refactorize, and so does the true-bounds phase 2 after the handoff when the
    // handoff does not perturb. Meanwhile the round's correction chooses its flips on fresh
    // reduced costs. When `true`, a strip that changed a cost under a valid `d̄` marks it stale,
    // and the next loop recomputes it: the same bulk removal HiGHS performs (strip, recompute the
    // duals from scratch, re-enter the loop). Observables: `Solution::dual_phase1_stale_entries`
    // (loops that started on reduced costs predating a strip: the carry's defect, `0` with the
    // lever on) and `Solution::dual_phase1_strip_recomputes` (the strips this arm answered with a
    // recompute). **Default `false`**, the carry, until it wins the ship-gate. It
    // changes the answer path, so it carries a same-optimum gate, not a byte-identity one.
    pub costshift_strip_recompute: bool,
    /// **post-handoff pace check.** When `true`, the true-bounds post-handoff loop (the abandon
    /// window armed by `dual_phase1_bound_flip`) samples its basic-value primal-infeasibility count
    /// every `PACE_CHECK_PERIOD` committed pivots and trips the existing cost-shift fallback EARLY
    /// when the loop cannot finish inside the window at its current pace: after a
    /// `PACE_CHECK_WARMUP`-pivot warmup (the bound-restore injection makes the count RISE first),
    /// the trailing `PACE_CHECK_WINDOW`-pivot removal rate projects the pivots still needed
    /// (`pinf_n / rate`); a projection past the window's remaining budget — or a non-positive rate
    /// — trips the cap to the current iteration, and the machinery falls back exactly as if the
    /// budget were spent. A grinding loop removes infeasibilities about an order of magnitude more
    /// slowly than a healthy one, so the check can trip it long before the window ends while
    /// healthy loops keep a wide margin. Changes the answer path only on solves that trip (earlier
    /// fallback, same cost-shift retry); the optimum is the same.
    ///
    /// **Default `true` since ADR 0049 (the post-handoff pace check is the default)**. When it
    /// reroutes a converging solve to cost-shift, that solve reaches the same optimum in about the
    /// same time, so a false trip is benign. `lp.simplex.method.dual.phase1.pace_check = false`
    /// turns it off.
    // **post-handoff pace check.** When `true`, the true-bounds post-handoff loop (the
    // abandon window armed by `dual_phase1_bound_flip`) samples its basic-value primal-infeasibility
    // count every `PACE_CHECK_PERIOD` committed pivots and trips the existing cost-shift fallback
    // EARLY when the loop cannot finish inside the window at its current pace: after a
    // `PACE_CHECK_WARMUP`-pivot warmup (the bound-restore injection makes the count RISE first —
    // greenbea 5 → 699 in its first ~260 post-handoff pivots), the trailing
    // `PACE_CHECK_WINDOW`-pivot removal rate projects the pivots still needed
    // (`pinf_n / rate`); a projection past the window's remaining budget — or a non-positive rate —
    // trips the cap to the current iteration, and the machinery falls back exactly as if the
    // budget were spent. Traced on atrato: the loop removes ~0.07 infeasibilities/pivot
    // against traininstance6's 0.7 and 80bau3b's 0.24, and is abandoned at 8158 pivots still 122
    // infeasible — the pace check trips it at ~2000, saving ~0.45 s of grind, while greenbea's
    // slowest window (0.126/pivot, ~1.5k projected vs ~18k remaining) keeps a >10× margin.
    // Changes the answer path only on cells that trip (earlier fallback, same cost-shift retry);
    // same-optimum gate, not byte-identity.
    // **Default `true` since ADR 0049 (the post-handoff pace check is the default)** (2026-08-16, the third promotion under ADR 0046 (the suite decides, not a leg or a cell; the verdict tier is the goal's)): Cruise
    // **0.9199** against the run's own null [0.9986, 1.0014], Sprint 0.9493, 22/22 `obj_ok` — the
    // trips are atrato 729 → 4967 iters at 0.6348 wall, loue 5843 → 2361 at 0.7050, neos-662469
    // 7095 → 3625 at 0.9251; every other cell iteration-identical. The forge validation showed the
    // trip's failure mode is benign: converging cells it reroutes (multicommodity-flow /
    // production-planning draws) land the same optimum at ~1.0 wall — cost-shift is a fine
    // destination — and the mcf class's mid-loop pinf_n RISE means no signal could separate it
    // anyway. `lp.simplex.method.dual.phase1.pace_check = false` is the pre-flip carry, the A arm of any re-race.
    pub phase1_pace_check: bool,
    /// **peak-armed pace window.** When `true`, the pace check's judged region opens
    /// `PACE_CHECK_WINDOW_PEAK` (500) pivots after the primal-infeasibility census peak stops
    /// rising, instead of the fixed `WARMUP + WINDOW` (2000): the bound-restore injection's end is
    /// an observable event, so a solve whose census peaks immediately stops paying thousands of
    /// probing pivots before its trip. A mid-loop census rise moves the peak forward and judgment
    /// self-postpones. Only meaningful while [`phase1_pace_check`](Self::phase1_pace_check) is on.
    ///
    /// **Default `true` since ADR 0050 (the pace check's window arms off the census peak)**. The
    /// peak-armed window turns the pace check into a lightweight phase-1 router: it trips on models
    /// the fixed warmup never reached. A few models get slower where the earlier trip hands
    /// cost-shift a worse basis. `lp.simplex.method.dual.phase1.pace_peak_arming = false` turns it
    /// off.
    // **peak-armed pace window.** When `true`, the pace check's judged region opens
    // `PACE_CHECK_WINDOW_PEAK` (500) pivots after the primal-infeasibility census peak stops
    // rising, instead of the fixed `WARMUP + WINDOW` (2000): the bound-restore injection's end is
    // an observable event, so a cell that peaks immediately (neos-662469 at pivot 63, loue at 0,
    // mcsched at 2 — the traces) stops paying 2200–3300 probing pivots before its trip. A
    // mid-loop census rise moves the peak forward and judgment self-postpones. Only meaningful
    // while [`phase1_pace_check`](Self::phase1_pace_check) is on.
    // **Default `true` since ADR 0050 (the pace check's window arms off the census peak)** (2026-08-16, the fourth promotion under ADR 0046 (the suite decides, not a leg or a cell; the verdict tier is the goal's)): Cruise
    // **0.9172** against the run's own null [0.9988, 1.0012], Sprint 0.9721, 22/22 `obj_ok`. The
    // peak-armed window turns the pace check into a lightweight phase-1 router: it now trips
    // beneficially on cells the fixed warmup never reached — neos-662469 0.6201 wall, seymour
    // 0.8315, csched007 0.9586 (1913 → 252 pivots), 25fv47 0.9477 (3075 → 998), degen3 0.9754 —
    // while the forge streams stay clean (tuning 0.9839 / held-out 1.0531, zero disqualifications).
    // mcsched (1.1278 on its suite node) and loue (1.0251) pay where the earlier trip hands
    // cost-shift a worse basis; filed as debt. `lp.simplex.method.dual.phase1.pace_peak_arming = false` is the pre-flip
    // carry, the A arm of any re-race.
    pub phase1_pace_peak_arming: bool,
    /// **Route phase 1 by the cold-start census**. `Some(bar)`: the solve takes the cost-shift
    /// phase 1 instead of the default bound-flip phase 1 when the wrong-signed nonbasic structurals
    /// at the all-logical start are almost all *flippable* — shiftable share `≤ bar`
    /// (`Solution::phase1_coldstart_shiftable / (flippable + shiftable)`; an empty census routes).
    /// Mechanism: both phase 1s flip the flippable set for free; on a model whose census is nearly
    /// all flippable the shifted-cost problem sits next to the true one (a handful of shifted
    /// columns, a short primal cleanup) and the bound-flip phase 1 pays a synthetic-subproblem
    /// solve plus post-handoff probing for nothing; on a model whose census is mostly shiftable the
    /// cost-shift path's post-strip primal cleanup grinds and the bound-flip phase 1 is right.
    /// **Default `None`** (never routes); the bar is still to be fitted. Firing observable
    /// [`Solution::phase1_routed_costshift`].
    // **Route phase 1 by the cold-start census**. `Some(bar)`: the solve takes the
    // cost-shift phase 1 instead of the bound-flip carry when the wrong-signed nonbasic
    // structurals at the all-logical start are almost all *flippable* — shiftable share
    // `≤ bar` (`Solution::phase1_coldstart_shiftable / (flippable + shiftable)`; an empty census
    // routes). Mechanism: both phase 1s flip the flippable set for free; on a cell whose census
    // is nearly all flippable the shifted-cost problem sits next to the true one (a handful of
    // shifted columns, a short primal cleanup: neos-662469 0.75 s → 0.49 s direct) and the
    // bound-flip carry pays a synthetic-subproblem solve plus post-handoff probing for nothing;
    // on a cell whose census is mostly shiftable the cost-shift path's post-strip primal cleanup
    // grinds (mcsched) and the carry is right. **Default `None`** (the carry, never routes)
    // until it wins the ship-gate; the bar is a forge-fitting question. Firing observable
    // [`Solution::phase1_routed_costshift`].
    pub phase1_auto_shift_share: Option<f64>,
    /// **dual-side strip on the cost-shift phase-1 path.** When `true`, everything the cost-shift
    /// path's dual loop optimized that is not the true cost — the phase-1 shift, the perturbation,
    /// the in-loop shifts — is removed by bounded strip → repair → re-solve rounds on the dual
    /// itself (boxed wrong signs flip to their other bound; one-sided/free ones re-shift by `−d̄_k`
    /// and the dual re-runs with the residual shrinking) instead of handing the whole stripped
    /// basis to the Devex primal cleanup. A one-shot strip's exposed wrong-sign set can grind
    /// degenerately on massively degenerate models, running the primal cleanup to its iteration
    /// cap. The grind is a property of the **scaled** solve — the shipped CLI composition
    /// (geometric-mean scaling). **Default `true`.** Touches only the cost-shift path
    /// (`lp.simplex.method.dual.phase1.use = "costshift"`, the census route, and the fall-back
    /// retry) — the default bound-flip phase 1 returns before this point, so the default solve path
    /// is byte-identical either way. `lp.simplex.method.dual.phase1.costshift.strip = false`
    /// selects the one-shot strip. Firing observable [`Solution::dual_strip_rounds`].
    // **dual-side strip on the cost-shift phase-1 path.** When `true`, everything the
    // cost-shift path's dual loop optimized that is not the true cost — the phase-1 shift, the
    // perturbation, the in-loop shifts — is removed by bounded strip → repair →
    // re-solve rounds on the dual itself (boxed wrong signs flip to their other bound;
    // one-sided/free ones re-shift by `−d̄_k` and the dual re-runs with the residual shrinking)
    // instead of handing the whole stripped basis to the Devex primal cleanup. That one-shot
    // strip's exposed wrong-sign set grinds degenerately on massively degenerate cells — mcsched
    // shifts ONE phase-1 column yet ran 296 988 primal-cleanup pivots to the cap (the
    // perturbation strip's tail, the census), reporting a MISMATCH on the very cell the
    // bound-flip carry's fall-back has no safety net on. The grind is a property of the
    // **scaled** solve — the shipped CLI composition (geometric-mean scaling); the unscaled
    // library `solve()` converges the same cell either way, which mid-diagnosis masqueraded as
    // the incident having self-resolved under/. **Default `true`.** Touches only
    // the cost-shift path (`lp.simplex.method.dual.phase1.use = "costshift"`, the census route, and the
    // fall-back retry) — the bound-flip carry returns before this seam, so the default solve
    // path is byte-identical either way. `lp.simplex.method.dual.phase1.costshift.strip = false` is the pre-one-shot
    // strip, the A arm of any re-race. Firing observable [`Solution::dual_strip_rounds`].
    pub costshift_strip: bool,
    /// **the primal pricing's movability screen.** When `true`, a FIXED nonbasic (`lo == hi`) is
    /// never priced as an entering candidate: it cannot move, so it imposes no dual sign condition
    /// — its reduced cost may take either sign at optimality — and "entering" it is a zero-width
    /// bound flip that changes nothing but its seat. The dual side already screens fixed columns
    /// out of its ratio test; without this the primal pricer does not, so the perturbation cleanup
    /// after a dual solve prices every equality row's slack whose reduced cost happens to be
    /// wrong-signed for its arbitrary seat and "flips" each of them at zero step, each a full
    /// pricing pass, on a basis that is already optimal. A fixed variable has no move direction, so
    /// excluding it is standard. The returned vertex is identical; only fixed nonbasics' seats can
    /// differ. Firing observable: `phases.primal2.iters` drops on a solve whose cleanup priced
    /// fixed slacks.
    ///
    /// **Default `true` since ADR 0076 (the primal pricing screens fixed nonbasics)**: it reduces
    /// the pivot count, at the same optimum. `lp.simplex.method.primal.fixed_screen = false` turns
    /// it off.
    // **the primal pricing's movability screen.** When `true`, a FIXED nonbasic (`lo == hi`)
    // is never priced as an entering candidate: it cannot move, so it imposes no dual sign
    // condition — its reduced cost may take either sign at optimality — and "entering" it is a
    // zero-width bound flip that changes nothing but its seat. The dual side already screens
    // fixed columns out of its ratio test; the primal pricer did not, so the perturbation
    // cleanup after a dual solve priced every equality row's slack whose reduced cost happened
    // to be wrong-signed for its arbitrary seat and "flipped" each of them at zero step — dfl001
    // (3 235 equality rows) spent 781 such pivots, each a full pricing pass, on a basis that
    // was already optimal (the cleanup census: 0 wrong signs at entry, 781 logical enterings,
    // objective unchanged). The same exclusion HiGHS's
    // primal makes (a fixed variable has no move direction). Same-optimum path change: the
    // returned vertex is identical, only fixed nonbasics' seats can differ. Firing observable:
    // `phases.primal2.iters` drops on a cell whose cleanup priced fixed slacks.
    // **Default `true` since ADR 0076 (the primal pricing screens fixed nonbasics)**: Tempo B/A
    // 0.9905 at 16 cycles within-run against the ADR 0075 (the maintained-violation CHUZR sweep is the shipped default) carry (sparse 0.9819, degenerate
    // 0.9696, dense 1.0005, node 0.9995), Sprint 0.9884, every cell the same optimum; dfl001
    // 19 791 → 19 010 pivots, greenbea 2 399 → 2 234, degen3 769 → 695.
    // `lp.simplex.method.primal.fixed_screen = false` is the pre-flip carry, the A arm of any re-race.
    pub primal_fixed_screen: bool,
    /// **class-routed entering-column FTRAN.** When `true`, `ftran_col` solves through
    /// [`Basis::ftran_sparse_col`](crate::lp::basis::Basis::ftran_sparse_col) — the entering column
    /// seeded sparse straight from `a_q`'s `(row, val)` pairs and routed hyper-sparse/dense on the
    /// `col_aq` class's **own** result-density estimate (the τ-class estimator is never shared).
    /// **Default `true`** (ADR 0019 (the class-routed entering-column FTRAN is the default)). Not
    /// bit-identical — the reachability solve reorders the triangular-solve arithmetic, so the
    /// pivot path can differ while the optimum does not
    /// (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    /// `lp.simplex.solves.ftran_col_routing = false` turns it off.
    // **class-routed entering-column FTRAN.** When `true`, `ftran_col` solves through
    // [`Basis::ftran_sparse_col`](crate::lp::basis::Basis::ftran_sparse_col) — the entering column
    // seeded sparse straight from `a_q`'s `(row, val)` pairs and routed hyper-sparse/dense on the
    // `col_aq` class's **own** result-density estimate (the same per-class density estimate HiGHS keeps; the τ-class
    // estimator is never shared). **Default `true`** (ADR 0019 (the class-routed entering-column FTRAN is the default)): the re-race after the
    // rebuild elimination won the Sprint ship-gate twice (B/A 0.9955 / 0.9945, the node leg at
    // 0.876 both runs — the first race read 1.0078 only because every fired solve dragged an
    // O(nnz U) adjacency rebuild behind it). NOT bit-identical — the reachability solve reorders
    // the triangular-solve arithmetic (a same-optimum path change, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    // `lp.simplex.solves.ftran_col_routing = false` is the A-arm off-switch (the default-flip drift-trap discipline).
    pub ftran_col_routing: bool,
    /// **sampled col-class density observation.** Feed the entering-column class's density
    /// estimator on **every** dense-routed solve, from a `1/K_COL_OBS_STRIDE` strided sample of
    /// the result, instead of on every `K_COL_OBS_STRIDE`-th solve from all of it.
    ///
    /// The scan budget is identical either way — `m / K_COL_OBS_STRIDE` positions per dense-routed
    /// solve — so this re-allocates the cost of observation rather than adding to it. Observing
    /// every position on every call is not an option: the full O(m) support count is 10-20% of a
    /// dense solve.
    ///
    /// What it buys is the sticky-gate asymmetry. The class estimator rises by halving the gap to
    /// the observation and falls by a 0.95 decay, so **one** fully dense result parks it (0 → 0.50,
    /// past the 0.15 ceiling in one step) while returning from 1.0 takes **37 consecutive sparse
    /// observations**. Under the time-strided carry those 37 have to be spread over 296 consecutive
    /// dense-routed solves with no dense result among them; observing every call needs 37. Which
    /// side of that boundary a model falls on is set by its refactorize interval, since the FTRAN
    /// result is at its sparsest just after the eta chain is cleared.
    /// Measured on a 105,209-row model: 21.7% of entering-column FTRAN results are sparse enough
    /// to route sparse, and only 12.4% of pivots actually did — the gate loses about 43% of the
    /// sparse routes that are there, and both the `x_B` fold and the DSE weight sweep inherit the
    /// decision (756 M entries scanned to visit 9.6 M).
    ///
    /// Default `false`, byte-identical to the strided scheme.
    // The scan budget is identical either way — `m / K_COL_OBS_STRIDE` positions per dense-routed
    // solve — so this re-allocates the carry's cost rather than adding one. The carry cannot
    // simply observe more: the full O(m) support count is 10-20% of a dense solve, and paying it
    // per call was measured at +3-11% wall on the never-firing cells.
    //
    // Default `false`, byte-identical to the carry.
    pub density_sampling: bool,
    /// **alpha cross-check drift signal (dual simplex).** When `true`, the dual loop's per-pivot
    /// drift guard is a scalar cross-check — compare the pivot element computed row-wise (`α_row =
    /// alpha[q]` from the pivot-row projection) and column-wise (`α_col = col[p]` from the entering
    /// FTRAN): `||α_col| − |α_row|| > NUMERICAL_TROUBLE_TOL · min(|α_col|, |α_row|)` with ≥1 eta
    /// since the last rebuild → refactorize (the usual recovery path, unchanged). When `false`, an
    /// FTRAN-residual sweep runs instead (`ftran_residual`: an O(nnz B) `B·col` product per pivot).
    /// **Default `true`** (ADR 0020 (the alpha cross-check is the dual spine's drift signal)). Not
    /// bit-identical on instances where either signal fires (refactorize timing moves, so the pivot
    /// path can differ while the optimum does not,
    /// REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    /// `lp.simplex.solves.drift_check = false` turns it off. Dual-only: the primal loops
    /// FTRAN before the leaving row exists, so they keep the residual sweep either way.
    // **alpha cross-check drift signal (dual spine).** When `true`, the dual loop's
    // per-pivot drift guard is the same scalar cross-check HiGHS runs — compare the pivot
    // element computed row-wise (`α_row = alpha[q]` from the pivot-row projection) and
    // column-wise (`α_col = col[p]` from the entering FTRAN):
    // `||α_col| − |α_row|| > NUMERICAL_TROUBLE_TOL · min(|α_col|, |α_row|)` with ≥1 eta since
    // the last rebuild → refactorize (the carry's recovery path, unchanged). When `false`, the
    // pre-flip FTRAN-residual sweep runs instead (`ftran_residual`: an O(nnz B) `B·col` product
    // per pivot). **Default `true`** (ADR 0020 (the alpha cross-check is the dual spine's drift signal)): Sprint ship-gate B/A **0.9609**, all ten cells
    // < 1, iteration-identical everywhere except 25fv47 (whose lone residual firing reads
    // below-tolerance at the pivot element — the eta-budget rebuild absorbs it, same optimum).
    // NOT bit-identical on instances where either signal fires (refactorize timing moves — a
    // same-optimum path change, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). `lp.simplex.solves.drift_check = false` is the A-arm
    // off-switch (the default-flip drift-trap discipline). Dual-only: the primal loops FTRAN
    // before the leaving row exists, so they keep the residual sweep either way.
    pub drift_check: bool,
    /// **Escalate the LU's threshold-pivoting tolerance on numerical trouble.** When the α
    /// cross-check ([`drift_check`](Self::drift_check)) fires within
    /// `PIVOT_ESCALATION_UPDATE_WINDOW` (10) etas of a rebuild, the factor itself — not eta drift —
    /// is the unstable thing, and the rebuild that follows is built at `τ ← min(5τ, 0.5)` (from
    /// 0.1): fewer admissible pivots, multipliers ≤ 1/τ, stability bought with fill. One-way within
    /// a solve; a fixed 0.1 has no answer to a model whose bases keep coming out ill-conditioned.
    /// **Default `false`**; not bit-identical when it fires (a different factor, a different path).
    /// Firing observable [`Solution::pivot_threshold_escalations`].
    // **Escalate the LU's threshold-pivoting tolerance on numerical trouble** (HiGHS
    // its reinvert-on-numerical-trouble rule). When the α cross-check
    // ([`drift_check`](Self::drift_check)) fires within `PIVOT_ESCALATION_UPDATE_WINDOW`
    // (10) etas of a rebuild, the factor itself — not eta drift — is the unstable thing, and the
    // rebuild that follows is built at `τ ← min(5τ, 0.5)` (from 0.1): fewer admissible pivots,
    // multipliers ≤ 1/τ, stability bought with fill. One-way within a solve; the carry's fixed 0.1
    // is a factorization that has no answer to a model whose bases keep coming out
    // ill-conditioned (the PILOT family: pilot87 stops on an unrepairable singular basis at a
    // deterministic pivot,; pilot presolve-on runs to the cap or converges depending on the
    // last bits of the PRICE arithmetic). **Default `false`** until it wins the ship-gate; not
    // bit-identical when it fires (a different factor, a different path). Firing observable
    // [`Solution::pivot_threshold_escalations`].
    pub pivot_threshold_escalation: bool,
    /// **Test-only / debug seams** — the dual Bland trigger and the bound-flip abandon-window
    /// overrides a correctness test uses to reach a fallback on a tiny instance (pluggability Phase
    /// 1). Both default `None`; production never sets them.
    // **Test-only / debug seams** — the dual Bland trigger and the bound-flip abandon-window overrides
    // a correctness gate uses to reach a fallback on a tiny instance (pluggability Phase 1).
    // Both default `None`; production never sets them, so the carry is unchanged.
    pub debug: DebugSeams,
    /// Whether and when to run [`DefaultPresolve`] before the solve.
    ///
    /// - [`PresolveMode::On`] — **the compiled default**: always presolve, unconditionally
    ///   (ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))).
    /// - [`PresolveMode::Off`] — never presolve: the explicit escape hatch for benchmarking, or for
    ///   correctness gating on the raw model.
    /// - [`PresolveMode::Auto`] — presolve only when the model's row count ≥
    ///   [`PRESOLVE_AUTO_ROWS_THRESHOLD`] (2 000). The earlier default, kept selectable.
    ///
    /// Only the default [`solve`] entry honors this; the `solve_with*` strategy entries stay raw.
    // - [`PresolveMode::On`] — **the compiled default**: always presolve, unconditionally
    //   (ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))). The row
    //   gate below was decided when presolve was net-negative on the medium tier; the reduction set
    //   has since changed materially and that regression is gone — degen3, the instance the gate
    //   was built around, now wins under presolve-ON. Measured a ~14% Sprint win over `Auto`, of
    //   which roughly half is the regime and half the aggregator.
    //
    // - [`PresolveMode::Auto`] — presolve only when the model's row count ≥
    //   [`PRESOLVE_AUTO_ROWS_THRESHOLD`] (2 000). The pre-flip default, kept as the A arm of a
    //   re-race; it is a tier gate, not a recommendation.
    pub presolve: PresolveMode,
    /// **The dualizer** — solve the LP dual of the (presolved) model and map the solution back
    /// ([`solve_dualized`](crate::lp::simplex::solve_dualized)). The dual form's basis has one row
    /// per primal column, so a tall model (rows ≫ columns) pivots on a basis a fraction the size.
    /// Whether it helps depends on the model, not only its shape, so it is a per-instance decision.
    /// **Default `false`**; `lp.simplex.dualize.mode = "on"` turns it on.
    // **The dualizer** — solve the LP dual of the (presolved) model and map the solution back
    // ([`solve_dualized`](crate::lp::simplex::solve_dualized)). The dual form's basis has one row per
    // primal column, so a tall model (rows ≫ columns) pivots on a basis a fraction the size;
    // GLOP's dualizer is its whole edge on `support10` (12k pivots against 136k with it forced
    // off). Measured per cell, not by shape: four of seven tall Tempo cells win offline (fastxgemm
    // 0.09, bnatt400 0.35, support10 0.78) and three lose (supportcase40 13.8), so the route is a
    // per-instance decision. **Default `false`** — a rung-1 static variant, default-off until a
    // forge-fitted route wins the ship-gate; `lp.simplex.dualize.mode = "on"` is the arm.
    pub dualize: bool,
    /// **Which loop solves the dual form** when [`dualize`](Self::dualize) (or its route) takes
    /// it. `Dual` (the default, the arm measured so far): the dual simplex on the dual form from
    /// its slack basis, which needs a dual phase 1 — the bound-flip method on a form with nothing
    /// to flip, abandoned after tens of thousands of pivots on support10. `Primal`: the
    /// maintained primal loop of the small-basis child from the `z` basis — one `z` column per
    /// dual row, `z⁺_j` where the minimisation cost is nonnegative and `z⁻_j` otherwise — which is
    /// primal feasible for the dual form by construction and, by complementarity, the shipped
    /// root's own slack-basis start seen from the other side: the same pivots on a basis of `n`
    /// rows, no phase 1. A `z` basis the form cannot seat, or a solve the dual form cannot
    /// classify, falls back to the `Dual` loop.
    pub dualize_loop: DualizeLoop,
    /// **The ratio test of the primal loops**: the primal simplex's phase 2, and the same loop
    /// where it cleans up after the dual has concluded and taken its perturbation off.
    /// `Harris` (the default) takes the largest pivot among the rows that block within the
    /// feasibility tolerance of the first. `Standard` takes the exact minimum ratio and prefers
    /// a larger pivot only among rows tied within a relative `1e-9`; any pivot above the
    /// feasibility tolerance is taken. At a degenerate vertex of a model with cut rows that
    /// admits pivots many orders of magnitude below the entering column's largest entry, and a
    /// few of them leave a basis the factorization calls singular. The CLI exposes
    /// `lp.simplex.method.primal.ratio_test`. Changes the pivots, never the optimum.
    pub primal_ratio_test: PrimalRatioTest,
    /// Whether to apply iterated geometric-mean matrix [scaling](crate::lp::scaling) before the
    /// first factorization. **Default `true`**. Honoured by the default
    /// [`solve`](crate::lp::simplex::solve) entry, and so by every library consumer (the Python
    /// bindings, a branch-and-bound code's root LP), as well as by the CLI. Scaling shrinks the
    /// coefficient-magnitude spread, which *can* cut both the iteration count and the conditioning
    /// — but only where the imbalance is cleanly row×column separable. The **residual-conditioning
    /// gate** (see [`crate::lp::scaling::GeometricMean`]) makes the default
    /// [`GeometricMean`](crate::lp::scaling::GeometricMean) fire only when scaling actually
    /// delivers a well-conditioned matrix (residual spread ≤ the bar), and otherwise leaves the
    /// solve byte-identical to an unscaled one. When it fires it is **not bit-identical**: the
    /// power-of-two factors add zero round-off, but the rebalanced reduced costs change the pivot
    /// path (the optimum is the same,
    /// REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)
    /// — never a wrong answer; the solution is unscaled on return so the reported `x`/objective are
    /// in original units). The CLI setting is `lp.simplex.scaling.enabled`. Composes with presolve:
    /// the reduced model is scaled, so both run.
    ///
    /// An optimum found without scaling (this option off, or the gate declined) is checked once
    /// more with each row's dual multiplied by the geometric mean of the row's entries. A row of
    /// large entries carries a dual too small for the absolute optimality tolerance to read its
    /// sign, so the unscaled solve can stop at a vertex that is not optimal. When the check finds
    /// such a row, the model is solved again with the scaling applied regardless of the gate, and
    /// [`Solution::rescaled_after_row_check`](crate::lp::Solution::rescaled_after_row_check)
    /// records it.
    // Whether to apply iterated geometric-mean matrix [scaling](crate::lp::scaling) before the first
    // factorization. **Default `true`**, as the whole open-source field scales (HiGHS
    // equilibration, Clp geometric, GLOP). Honoured by the default
    // [`solve`](crate::lp::simplex::solve) entry, and so by every library consumer (the Python
    // bindings, a branch-and-bound code's root LP), as well as by the CLI.
    // Scaling shrinks the coefficient-magnitude spread, which *can* cut both the iteration count and
    // the conditioning — but only where the imbalance is cleanly row×column separable. The
    // **residual-conditioning gate** (see [`crate::lp::scaling::GeometricMean`]) makes the default
    // [`GeometricMean`](crate::lp::scaling::GeometricMean) fire only when scaling actually delivers a
    // well-conditioned matrix (residual spread ≤ the bar): on the Sprint cross-section it fires on
    // csched007 (~4× wall win) and the node-LP members (neutral, same optimum) and **declines**
    // greenbea/25fv47/scfxm2 (whose spread stays ill-conditioned after scaling — a measured wall
    // loss/flat), leaving those solves byte-identical to the unscaled carry. When it fires it is
    // **not bit-identical**: the power-of-two factors add zero round-off, but the rebalanced reduced
    // costs change the pivot path (a same-optimum path change, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) — never a wrong
    // answer; the solution is unscaled on return so the reported `x`/objective are in original
    // units). The CLI setting is `lp.simplex.scaling.enabled`.
    // Composes with presolve: the reduced model is scaled, so both run.
    pub scale: bool,
    /// **primal start-construction (crash).** When `true` **and** the [`Driver::Primal`] driver
    /// runs, the solve replaces the all-logical starting basis with a **nonsingular structural
    /// crash basis** — a network spanning forest (pure 2-entry columns, union-find) bootstrapping a
    /// Hellerman–Rarick / LTSF singleton cascade — before the first factorization, so the primal
    /// starts far closer to feasible (on a network-like model the crash can land the optimal
    /// structural basis outright, with zero iterations). Without the crash, the primal is slower
    /// than the dual on network-like node roots. **Default `false`** (opt-in): the default dual
    /// never reads it and the no-crash primal is byte-identical (the branch is not taken). A crash
    /// basis can be singular, unlike `B = −I`; the existing rank-completion repair is the
    /// correctness safety net. Same optimum by construction — the crash only changes the starting
    /// vertex, never the answer
    /// (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    /// The CLI exposes `lp.simplex.method.primal.start_crash`. Ignored by the dual driver.
    // **primal start-construction (crash).** When `true` **and** the [`Driver::Primal`] driver
    // runs, the solve replaces the all-logical starting basis with a **nonsingular structural crash
    // basis** — a network spanning forest (pure 2-entry columns, union-find) bootstrapping a
    // Hellerman–Rarick / LTSF singleton cascade — before the first factorization, so the primal
    // starts far closer to feasible (on `ic97` the crash lands the exact optimal structural basis, 0
    // iterations, matching GLOP). The load-bearing half of the node-shape method race: our own
    // primal is *worse* than our dual on network-like node roots (`ic97` 970 iters) without the
    // start, while GLOP's structural crash solves the same root in 0 iterations. **Default
    // `false`** (opt-in, carry sacrosanct): the dual carry never reads it and the no-crash primal
    // is byte-identical (the branch is not taken). A crash basis can be singular, unlike `B = −I`;
    // the existing rank-completion repair is the correctness safety net. Same-optimum by
    // construction — the crash only changes the starting
    // vertex, never the answer (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). The CLI exposes `lp.simplex.method.primal.start_crash`. Ignored by the
    // dual driver.
    pub start_crash: bool,
    /// **the node-shape method selector.** When `true`, the default [`solve`] entry scans the
    /// (post-presolve) model for **network-likeness** and routes a network-like model to the
    /// **primal + [`start_crash`](Self::start_crash)** configuration, leaving everything else on
    /// the **default dual**. A pure *routing* choice
    /// (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))):
    /// the answer is the same whichever side runs it; only the pivot path differs. The detector is
    /// `node_shape_route` — 2-entry-column share ≥ threshold **and** max constraint-row degree ≤
    /// threshold, O(nnz). **Default `false`** (opt-in): off, the selector never runs and the
    /// shipped path is byte-identical. The routing decision is surfaced on
    /// [`Solution::node_shape_route`](crate::lp::solution::Solution::node_shape_route) and the CLI
    /// `lp.simplex.method.use = "by_shape"`. Honored only by the default [`solve`] entry (and the CLI);
    /// the `solve_with*` strategy entries run the composition they are handed.
    // **increment 2 — the node-shape method selector.** When `true`, the default [`solve`]
    // entry scans the (post-presolve) model for **network-likeness** and routes a network-like model
    // to the **primal + [`start_crash`](Self::start_crash)** configuration, leaving everything else on
    // the **dual carry**. A pure *routing* choice (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)) / the soul's *"Many approaches, raced"* —
    // a statically-selected variant): the answer is the same whichever side runs it; only the pivot
    // path differs. The detector is `node_shape_route` — 2-entry-column share ≥ threshold **and** max
    // constraint-row degree ≤ threshold, O(nnz), the field's network-detection signal — validated to
    // route the network-like node roots to the crash (where it wins) and everything else (the
    // Sprint/Cruise cross-section, the non-network node LPs, the crash-hostile shapes) to the carry,
    // with **zero false positives** on the validated corpus. **Default `false`** (opt-in, carry
    // sacrosanct): off, the selector never runs and the shipped path is byte-identical. The routing
    // decision is surfaced on [`Solution::node_shape_route`](crate::lp::solution::Solution::node_shape_route)
    // (the non-vacuity / carry-tax observable) and the CLI `lp.simplex.method.use = "by_shape"`. Honored only by the
    // default [`solve`] entry (and the CLI); the `solve_with*` strategy entries run the composition
    // they are handed.
    pub method_by_shape: bool,
    /// **narrow-reopt DSE routing.** When `Some(t)`, the warm-start [`reoptimize`] entry routes the
    /// DSE weight recompute of that re-solve to the **per-row** BTRAN kernel whenever the model is
    /// narrow (`m < t` rows), leaving the batched kernel armed at and above the bar. The batched
    /// kernel's saving is `recompute count × per-recompute saving`, the saving grows steeply with
    /// `m`, and on tiny warm re-solves (the branch-and-bound node stream) the batched pass's fixed
    /// setup never amortizes — the per-row hyper-sparse path is the right kernel there. This is a
    /// **workload-context constant**, not per-instance routing: the bar is a hand-picked value,
    /// applied only on the warm re-solve path; cold solves (the root, the LP lane) never read it.
    /// **Default `None`** (off, byte-identical): the reoptimize entry leaves the shipped batched
    /// default untouched. One `O(1)` compare per re-solve at entry — the pivot loop never sees it.
    /// The MIP CLI exposes `mip.lp.node.dse_per_row_below=M`; its effect shows on the aggregated
    /// node-stream counters (`Solution::lp_dse_batched_recomputes` pinned to 0 below the bar). Only
    /// meaningful under `lp.simplex.method.dual.pricing.use = "steepest"` (like the knob it
    /// routes).
    // **narrow-reopt DSE routing.** When `Some(t)`, the warm-start [`reoptimize`] entry
    // routes the DSE weight recompute of that re-solve to the **per-row** BTRAN carry kernel
    // whenever the model is narrow (`m < t` rows), leaving the batched kernel armed at and
    // above the bar. The mechanism is the node-leg economics: a
    // batched win is `recompute count × per-recompute prize`, the prize grows steeply with `m`,
    // and on tiny warm re-solves (the branch-and-bound node stream) the batched pass's fixed
    // setup never amortizes — the per-row hyper-sparse path is the right kernel there. This is a
    // **workload-context constant**, not per-instance routing (the `methodology` line): the
    // bar is a hand-picked value calibrated on LP-side data, applied only on the warm re-solve
    // path; cold solves (the root, the LP lane) never read it. **Default `None`** (off, carry
    // byte-identical): the reoptimize entry leaves the shipped batched default untouched. One
    // `O(1)` compare per re-solve at entry — the pivot loop never sees it. The MIP CLI exposes
    // `mip.lp.node.dse_per_row_below=M`; non-vacuity is observable on the aggregated node-stream
    // counters (`Solution::lp_dse_batched_recomputes` pinned to 0 below the bar). Only
    // meaningful under `lp.simplex.method.dual.pricing.use = "steepest"` (like the knob it routes).
    pub dse_reopt_per_row_below: Option<usize>,
    /// **x_B resync-cadence sweep seams** — override the two hand-picked constants that decide how
    /// often the long-chain guard calls `recompute_basic_values` (an `O(nnz(A))` nonbasic sweep plus
    /// a dense FTRAN, so each call is priced like a small refactorize).
    ///
    /// [`resync_margin_pivots`](Self::resync_margin_pivots) overrides `XB_RESYNC_MARGIN` (`10` since
    /// ADR 0028 (cut the x_B resync margin 50 → 10); `50` restores the earlier value): the guard
    /// resyncs on every pivot whose eta count is within this many of the eta budget. Because the
    /// budget is also a constant (`DEFAULT_ETA_BUDGET = 200`), the pair fixes the guard's firing
    /// rate at `margin / budget` — **5% of all pivots** at the shipped `10`.
    ///
    /// That ratio is the reason the constant is what it is: the two constants had been picked
    /// independently, and at the earlier `50` the implied firing rate was about 25% of pivots on
    /// models that run their chains to the budget.
    ///
    /// **Defaults `None`** ⇒ the compiled const, so the shipped build is byte-identical and the
    /// production value stays compile-time. Lowering the margin is **not** bit-identical and is not
    /// free: the guard exists because incremental `x_B` drift near the end of a long chain corrupts
    /// the ratio test into a *false* `Infeasible`/`Unbounded` on an ill-conditioned budget-capped
    /// solve. Any change needs a same-optimum check over hard models, not just a timing. Observable
    /// via `stats.xb_resyncs`.
    // [`resync_margin_pivots`](Self::resync_margin_pivots) overrides `XB_RESYNC_MARGIN` (`10` since
    // ADR 0028 (cut the x_B resync margin 50 → 10); `50` reaches the pre-flip carry): the guard resyncs on every pivot whose eta count
    // is within this many of the eta budget. Because the budget is also a constant
    // (`DEFAULT_ETA_BUDGET = 200`), the pair fixes the guard's firing rate at `margin / budget` —
    // **5% of all pivots** at the shipped `10`.
    //
    // **Defaults `None`** ⇒ the compiled const, so the shipped build is byte-identical and the
    // production value stays compile-time. Lowering the margin is **not** bit-identical and is not
    // free: the guard exists because incremental `x_B` drift near the end of a long chain corrupts
    // the ratio test into a *false* `Infeasible`/`Unbounded` on an ill-conditioned budget-capped
    // solve. Any change needs the same-optimum oracle over the hard tier, not just a wall
    // number. Observable via `stats.xb_resyncs`.
    // That ratio is the whole reason the constant moved, and the history is worth keeping because
    // it is the argument for reading the pair rather than either value: at the previous `50` the
    // implied rate was **25%**, which the 2026-08-02 cost anatomy measured on every Cruise heavy
    // that runs its chains to the budget (degen3 550/2293, greenbea 900/3879, 80bau3b 950/3919,
    // 25fv47 700/3015 = 23–24%), at 6–14% of those instances' wall. The two constants had been
    // picked independently and never measured as the ratio they form.
    pub resync_margin_pivots: Option<usize>,
    /// [`resync_period_pivots`](Self::resync_period_pivots) overrides `XB_RESYNC_PERIOD` (`64`): off the
    /// margin window, the basic values are recomputed from scratch every this many pivots. `0`
    /// disables the periodic path entirely (the margin window and refactorize recomputes remain —
    /// HiGHS's own cadence recomputes primal values only on INVERT). The compiled `64` predates
    /// the ADR 0028 (cut the x_B resync margin 50 → 10) margin re-measure and was never swept; at ~62 extra full recomputes per 4000
    /// iterations it is priced at ~1-2% of heavy wall. Same hazard class as the margin: a longer
    /// period trades recompute wall against incremental `x_B` drift, so any change needs the
    /// same-optimum oracle, not just a wall number. Observable via `stats.xb_periodic_resyncs`.
    pub resync_period_pivots: Option<u64>,
    /// **Adaptive long-chain resync cadence** (`false` by default, byte-identical). The long-chain
    /// guard fires on **position**: every pivot inside the last
    /// [`resync_margin_pivots`](Self::resync_margin_pivots) steps of the eta budget, whatever the model.
    /// Armed, it fires on **measurement** instead — it keeps firing until a firing shows the error
    /// it replaced was quiet, then skips a run of firings that doubles after each further quiet one
    /// and collapses to zero the moment one is not.
    ///
    /// The measurement is free: the guard recomputes `x_B` from scratch anyway, so comparing the
    /// maintained vector against that recompute before the overwrite costs one pass over the basic
    /// rows and no extra solve. Nothing is computed when this is off.
    ///
    /// **Why a measured cadence is the right shape here**: the drift the guard replaces differs by
    /// seven orders of magnitude between models, and it differs *against* the cost. On some models
    /// the guard fires thousands of times and takes a large share of the solve to replace an error
    /// orders of magnitude below [`feasibility_tol`](Self::feasibility_tol), unable to move any
    /// decision taken at it; on others it replaces errors far above it. A positional guard cannot
    /// tell those apart; one measurement can.
    ///
    /// **What a skip risks, exactly:** nothing the eta chain does not already permit. The
    /// refactorize at the end of the chain recomputes `x_B` regardless, so skipping a long-chain
    /// firing has the same exposure as `resync_margin_pivots = 0` — and it is strictly tighter than
    /// that arm, because one non-quiet measurement puts the guard back on every pivot of the
    /// window.
    ///
    /// **Why the feedback loop cannot talk itself into ignorance.** A firing measures the drift
    /// accumulated *since the last recompute*, not since the last pivot — so after a skip run it
    /// covers every opportunity that run passed over, and a refactorize bounds the span it can
    /// cover. Skipping more therefore measures more drift, and the run collapses on the first
    /// reading that is not quiet. A cadence that sampled a fixed position in the window instead
    /// would have the opposite property, because drift inside a chain grows monotonically and an
    /// early sample would systematically under-read it.
    // **Adaptive long-chain resync cadence** (`false` — the byte-identical carry). The long-chain
    // guard fires on **position**: every pivot inside the last [`resync_margin_pivots`](Self::resync_margin_pivots) steps of the
    // eta budget, whatever the model. Armed, it fires on **measurement** instead — it keeps firing
    // until a firing shows the error it replaced was quiet, then skips a run of firings that
    // doubles after each further quiet one and collapses to zero the moment one is not.
    //
    // **Why a measured cadence is the right shape here** (2026-09-10): the drift the guard
    // replaces splits the corpus by seven orders of magnitude, and it splits *against* the cost.
    // ken-18 and stormg2-125 — which carry 42-54 % of the two biggest gate cells' wall in resyncs
    // — fire 10,023 times between them to replace an error that never reaches `1.3e-11`, four
    // orders below [`feasibility_tol`](Self::feasibility_tol) and unable to move any decision
    // taken at it. pilot87 replaces `19.6`. A positional guard cannot tell those apart; one
    // measurement can.
    pub resync_margin_adaptive: bool,
    /// **The quiet bar** the adaptive cadence above decides on, as a fraction of
    /// [`feasibility_tol`](Self::feasibility_tol) — `None` takes the compiled
    /// `XB_ADAPTIVE_QUIET_FRACTION` (`1.0 / 64.0`). Read only when
    /// [`resync_margin_adaptive`](Self::resync_margin_adaptive) is armed.
    ///
    /// Exposed so the value can be **swept without rebuilding** — it is a value still to be fitted,
    /// and a sweep needs to vary it per solve rather than per binary.
    /// (`lp.simplex.factorization.rebuild.fill_clock` is the same idea reached a different way: its α
    /// is a runtime setter on the `Basis`, not an option, which is why the default-configuration
    /// pin below cannot see it.)
    // Exposed so the value can be **swept without rebuilding** — it is a fitted value owed to the
    // forge (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)), and the corpus to fit it on only became available on 2026-09-12, so a
    // sweep needs to vary it per solve rather than per binary. (`lp.simplex.factorization.rebuild.fill_clock` is the same
    // idea reached a different way: its α is a runtime setter on the `Basis`, not an option, which
    // is why the carry pin below cannot see it.)
    pub resync_quiet_share: Option<f64>,
    /// **The doubling backoff's ceiling** for the adaptive cadence — `None` takes the compiled
    /// `XB_ADAPTIVE_SKIP_CAP` (`1024`). Read only when
    /// [`resync_margin_adaptive`](Self::resync_margin_adaptive) is armed.
    ///
    /// This is the cadence constant proper: it trades recompute cost against how stale the
    /// *decision* may get, so its optimum is a function of solve length and it has to be fitted at
    /// the solve lengths where the cadence matters.
    // This is the cadence constant proper: it trades recompute cost against how stale the
    // *decision* may get, so its optimum is a function of solve length and it has to be fitted at
    // the operating point the lever's wins actually sit at (`climb` and `haul`).
    pub resync_skip_cap: Option<u32>,
    /// **The periodic `x_B` resync fires on the drift it last replaced** —
    /// ADR 0091 (the long-chain x_B guard fires on measured drift)'s rule applied to the second
    /// trigger. By default the basic values are recomputed from scratch every `XB_RESYNC_PERIOD`
    /// (64) pivots on a short chain, whatever the model, and that cadence is the last unconditional
    /// resync. On some models every periodic firing replaces an error orders of magnitude under
    /// [`feasibility_tol`](Self::feasibility_tol), while on ill-conditioned ones the refresh is
    /// what keeps the pivot count down.
    ///
    /// Armed, the periodic trigger keeps its own skip run, decided by the same rule and the same
    /// two constants as the long-chain one ([`resync_quiet_share`](Self::resync_quiet_share),
    /// [`resync_skip_cap`](Self::resync_skip_cap)): a firing that replaced a quiet drift
    /// doubles the run of periodic opportunities passed over, one that did not collapses it to
    /// zero. The two runs are independent — the long-chain cadence under
    /// [`resync_margin_adaptive`](Self::resync_margin_adaptive) is untouched by this flag — because a
    /// periodic opportunity comes every 64 pivots and a long-chain one every pivot of the window,
    /// so one shared run would let the frequent trigger decide for the rare one.
    ///
    /// **What a skip risks, exactly:** the exposure of `resync_period_pivots = 0` — the refactorize at
    /// the end of every eta chain still recomputes `x_B`, so no skip run outlives a chain — and
    /// strictly tighter than that setting, because one non-quiet measurement puts the refresh back
    /// on every period. This keeps the refresh on the ill-conditioned models where removing the
    /// period entirely costs pivots.
    ///
    /// Default off.
    // **The periodic `x_B` resync fires on the drift it last replaced** — ADR 0091 (the long-chain x_B guard fires on measured drift)'s rule applied
    // to the second trigger. The carry recomputes the basic values from scratch every
    // `XB_RESYNC_PERIOD` (64) pivots on a short chain, whatever the model, and that cadence is
    // the last unconditional resync: on `stormg2-125` every one of its 1,015 periodic firings
    // replaces an error below `2.4e-11` (four orders under [`feasibility_tol`](Self::feasibility_tol)),
    // while on `greenbeb` 33 of 86 replace more than `1e-7` and the solve takes 3.8× the pivots
    // without the refresh (the 2026-09-09 ill-conditioned read, the reason the cadence's
    // retirement was reverted).
    //
    // **What a skip risks, exactly:** the exposure of `resync_period_pivots = 0` — the refactorize at
    // the end of every eta chain still recomputes `x_B`, so no skip run outlives a chain — and
    // strictly tighter than that arm, because one non-quiet measurement puts the refresh back on
    // every period. The 2026-09-09 read priced `period = 0` at Tempo 0.9234 and refused it on
    // greenbeb's pivot count; this is the form of the cadence that keeps greenbeb's refresh.
    //
    // Default-off race arm until the ship-gate reads it.
    pub resync_period_adaptive: bool,
    /// **The drift-triggered rebuild.** Off (the default): the eta chain ends on the synthetic
    /// clock or on the 200-eta count budget (`DEFAULT_ETA_BUDGET`), whichever first — on a
    /// near-diagonal factor the count fires every 200 pivots while the clock never trips. On: the
    /// periodic `x_B` resync, which measures the drift it replaces
    /// (ADR 0091 (the long-chain x_B guard fires on measured drift)), requests the next pivot's
    /// rebuild when that drift is above the quiet bar (`feasibility_tol / 64`, the cadence's own
    /// constant), and the count budget rises to the memory guard `ETA_CHAIN_GUARD`. A global cap
    /// above 200 costs pivots on ill-conditioned models, because the cap is a de-facto drift bound;
    /// this option makes the bound the measured drift itself. Default off; an explicit
    /// `--eta-budget` wins over the guard.
    // **The drift-triggered rebuild.** Off (the carry): the eta chain ends on the synthetic
    // clock or on the 200-eta count budget (`DEFAULT_ETA_BUDGET`), whichever first — on a
    // near-diagonal factor the count fires every 200 pivots while the clock never trips (337 of
    // 339 rebuilds on stormg2-125, a quarter of its wall). On: the periodic `x_B` resync, which
    // measures the drift it replaces (ADR 0091 (the long-chain x_B guard fires on measured drift)), requests the next pivot's rebuild when
    // that drift is above the quiet bar (`feasibility_tol / 64`, the cadence's own constant),
    // and the count budget rises to the memory guard `ETA_CHAIN_GUARD`. The June 2026 read that
    // refused a global cap of 500 (greenbea +28% pivots, 25fv47 +59%) found the 200 cap
    // load-bearing as a de-facto drift bound; this arm makes the bound the measured drift
    // itself. Default off, a race arm until the gate reads it; an explicit `--eta-budget` wins
    // over the guard.
    pub rebuild_on_drift: bool,
    /// **The eta-walk work clock** (`lp.simplex.factorization.rebuild.work_clock = RHO|off`, default
    /// `off`): a refactorize cadence that measures both sides of the trade in deterministic counts.
    /// Every hyper-sparse solve leg ticks the nodes its reach visited (`reach.topo.len()`; a dense
    /// leg ticks `m`), the ticks accumulate since the last rebuild, and the basis is rebuilt when
    /// they exceed `RHO` times the fresh factor's nonzeros — its off-diagonal fill (`base_fill`,
    /// the denominator of
    /// ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)) plus the `m`
    /// diagonal entries every solve walks. The visited nodes track the U leg's time closely, while
    /// the eta file's size (the numerator of
    /// ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)) and U's stored
    /// fill do not move with the chain's cost. While armed the 200-eta count budget becomes the
    /// memory guard (`ETA_CHAIN_GUARD`, 4000) unless an explicit
    /// `lp.simplex.factorization.rebuild.eta_budget` is set; the residual trigger and the clock of
    /// ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default) stay.
    /// `stats.work_clock_refactorizes` counts the rebuilds it ordered.
    // **The eta-walk work clock** (`lp.simplex.factorization.rebuild.work_clock = RHO|off`, default `off`): a
    // refactorize cadence that measures both sides of the trade in deterministic counts. Every
    // hyper-sparse solve leg ticks the nodes its reach visited (`reach.topo.len()`; a dense leg
    // ticks `m`), the ticks accumulate since the last rebuild, and the basis is rebuilt when they
    // exceed `RHO` times the fresh factor's nonzeros — its off-diagonal fill (`base_fill`, the
    // denominator of ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default))
    // plus the `m` diagonal entries every solve walks. The
    // 2026-09-19 fill read on stormg2-125, ken-18 and two forge instances found the visited nodes
    // track the U leg's time at 20–27 ns a node on all eight rows, while the eta file's size
    // (the numerator of ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)) and U's stored
    // fill do not move with the chain's cost. While armed
    // the 200-eta count budget becomes the memory guard (`ETA_CHAIN_GUARD`, 4000) unless an
    // explicit `lp.simplex.factorization.rebuild.eta_budget` is set; the residual trigger and the clock of
    // ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default) stay.
    // `RHO` is fitted on the forge, never on a suite; `stats.work_clock_refactorizes` counts the
    // rebuilds it ordered.
    pub rebuild_work_clock: Option<f64>,
    /// **The amortized refactorize clock** (`lp.simplex.factorization.rebuild.amortized_clock`, default
    /// `true`, ADR 0214 (a chain runs past the count budget while its updates cost less than a
    /// rebuild)): a chain that reaches the eta-count budget runs on while the work the forward
    /// solves have spent in the update part of the factor since the last rebuild — the FT row etas
    /// and the `U` columns the updates appended — is below the rebuild's own work, up to the memory
    /// guard (`ETA_CHAIN_GUARD`). It only lengthens a chain the budget would cut, so every chain the
    /// budget never reaches keeps the pivot path it takes without the clock. Both sides are deterministic tick counts
    /// with the weights HiGHS's dual simplex uses for its own amortized rule (a row eta 20 plus 5
    /// per entry, an appended column 10 plus 15 per entry it applies; reading the basis 60 per
    /// entry and 80 per row, storing the factor 80 per entry, finishing it 80 per row and 60 per
    /// entry), so no constant is fitted here.
    pub rebuild_amortized_clock: bool,
    /// **The instance-adaptive DSE-recompute route.** When armed, the solve entry decides, per
    /// instance, whether the batched B⁻ᵀ row-norms DSE recompute should run or the per-row BTRAN
    /// recompute should — a decision tree fitted offline on a synthetic corpus (exported as
    /// generated Rust in [`crate::lp::adaptive::instance`]). Always-on batching is slower on tiny
    /// warm-started instances (the batched kernel's fixed setup never amortizes) and faster
    /// elsewhere; routing keeps both sides. Features are the **solve-time model dimensions** (rows,
    /// cols, nnz of the model the entry receives — post-presolve in the presolved pipelines),
    /// computed in-process at the point the knob is set, identical to how the training rows were
    /// measured. The routed decision is applied through
    /// [`Basis::set_dse_recompute_batched_hint`](crate::lp::basis::Basis::set_dse_recompute_batched_hint)
    /// (a no-op for basis impls without the batched kernel) and surfaced on
    /// [`Solution::adaptive_dse_batch`](crate::lp::solution::Solution::adaptive_dse_batch).
    ///
    /// **Tri-state.** `None` (the default) is *unset* — the unit takes einheit's compiled default,
    /// [`crate::lp::adaptive::instance::DSE_BATCH_DEFAULT`]. `Some(true)`/`Some(false)` is an explicit
    /// setting that outranks it. Read it through
    /// [`adaptive_dse_batch_enabled`](Self::adaptive_dse_batch_enabled), never directly. The CLI
    /// exposes `lp.simplex.method.dual.pricing.steepest.recompute = "auto"`, and an explicit
    /// `lp.simplex.method.dual.pricing.steepest.recompute` (a pin on the routed knob itself)
    /// always wins over the route. Only meaningful under `lp.simplex.method.dual.pricing.use = "steepest"` (like the knob it
    /// routes).
    // **The instance-adaptive DSE-recompute route.** When armed, the solve entry decides,
    // per instance, whether the batched B⁻ᵀ row-norms DSE recompute (the kernel) should run
    // or the per-row BTRAN carry should — a decision tree fitted offline on a forge tuning corpus
    // (trained offline, exported as generated Rust in [`crate::lp::adaptive::instance`]). The prize
    // is: static-ON regresses tiny warm-started instances ~3% (the batched kernel's fixed setup
    // never amortizes) while winning ~10% elsewhere; routing keeps both sides. Features are the
    // **solve-time model dimensions** (rows, cols, nnz of the model the entry receives —
    // post-presolve in the presolved pipelines), computed in-process at the point the knob is set,
    // identical to how the training rows were measured. The routed decision is applied through
    // [`Basis::set_dse_recompute_batched_hint`](crate::lp::basis::Basis::set_dse_recompute_batched_hint)
    // (a no-op for basis impls without the batched kernel) and surfaced on
    // [`Solution::adaptive_dse_batch`](crate::lp::solution::Solution::adaptive_dse_batch) (the
    // non-vacuity observable).
    pub adaptive_dse_batch: Option<bool>,
    /// **The instance-adaptive refactorize-clock route.** When armed, the solve entry decides, per
    /// instance, which synthetic refactorize clock α this model should run under: the shipped
    /// constant, the eager setting, or the clock disarmed
    /// ([`crate::lp::adaptive::instance::RefactorClockRoute`]). Different models are fastest under
    /// different α, so no single constant serves them all.
    ///
    /// Features are the **solve-time model dimensions**
    /// ([`crate::lp::adaptive::instance::ModelDims`]) — the model this entry receives, post-presolve in
    /// the presolved pipelines — computed in-process at the point the knob is set, identical to how
    /// the training rows were measured. The routed decision is applied through
    /// [`Basis::set_refactor_clock_hint`](crate::lp::basis::Basis::set_refactor_clock_hint) (a no-op
    /// for basis impls without a synthetic clock) and surfaced on
    /// [`Solution::adaptive_refactor_clock`](crate::lp::solution::Solution::adaptive_refactor_clock).
    ///
    /// **Tri-state.** `None` (the default) is *unset* — the unit takes einheit's compiled default,
    /// [`crate::lp::adaptive::instance::REFACTOR_CLOCK_DEFAULT`]. `Some(true)`/`Some(false)` is an
    /// explicit setting that outranks it. Read it through
    /// [`adaptive_refactor_clock_enabled`](Self::adaptive_refactor_clock_enabled), never directly.
    /// The CLI exposes `lp.simplex.factorization.rebuild.fill_clock = "auto"`, and an
    /// explicit `lp.simplex.factorization.rebuild.fill_clock` (a pin on the routed knob itself) always wins over the route.
    // **The instance-adaptive refactorize-clock route.** When armed, the solve entry
    // decides, per instance, which synthetic refactorize clock α this model should run under: the
    // shipped constant, the eager arm, or the clock disarmed
    // ([`crate::lp::adaptive::instance::RefactorClockRoute`]). The prize is the heterogeneity the
    // per-instance oracle audits measured — a 0.9173 per-instance oracle over these three
    // arms on the Cruise cross-section, where no single α collects the spread (25fv47 −22% and
    // greenbea −10% eager; sctap2, roll3000 and degen3 disarmed; 80bau3b and csched007 keeping
    // the constant).
    pub adaptive_refactor_clock: Option<bool>,
    /// **The instance-adaptive dual-pricer route (`compound`).** When armed, the solve entry
    /// decides, per instance, which pricer this model runs under: the hard compound
    /// ([`EdgeWeightMode::DualSteepestEdge`], the shipped default) or the soft one
    /// ([`EdgeWeightMode::DualDevex`]) — [`crate::lp::adaptive::instance::CompoundRoute`]. Devex
    /// from pivot 0 is much faster on some models and much slower on others, so no single pricer
    /// serves them all, and the choice cannot be taken mid-solve — so it is taken before the solve
    /// and held.
    ///
    /// Features are the **solve-time model dimensions**
    /// ([`crate::lp::adaptive::instance::ModelDims`]) — the model this entry receives,
    /// post-presolve in the presolved pipelines — computed in-process at the point the knob is set,
    /// identical to how the training rows were measured. Unlike the two units above this one is not
    /// a basis hint: it decides an `Options` member, so a routed solve runs against an amended
    /// *copy* and the default path never clones. The decision is surfaced on
    /// [`Solution::adaptive_compound`](crate::lp::solution::Solution::adaptive_compound).
    ///
    /// **Tri-state.** `None` (the default) is *unset* — the unit takes einheit's compiled default,
    /// [`crate::lp::adaptive::instance::COMPOUND_DEFAULT`]. `Some(true)`/`Some(false)` is an explicit
    /// setting that outranks it. Read it through
    /// [`adaptive_compound_enabled`](Self::adaptive_compound_enabled), never directly. The CLI
    /// exposes `lp.simplex.method.dual.pricing.use = "auto"`, and an explicit `lp.simplex.method.dual.pricing.use` (a
    /// pin on the routed knob itself) always wins over the route.
    // **The instance-adaptive dual-pricer route (`compound`).** When armed, the solve entry
    // decides, per instance, which pricer this model runs under: the hard compound
    // ([`EdgeWeightMode::DualSteepestEdge`], the shipped carry) or the soft one
    // ([`EdgeWeightMode::DualDevex`]) — [`crate::lp::adaptive::instance::CompoundRoute`]. The prize is
    // the cross-section spread increment 5 measured: Devex from pivot 0 wins 0.83× on
    // fastxgemm-n2r6s0t2 and 0.648× on CMS750_4, and loses 1.98× on seymour. No single pricer
    // collects that, and the choice cannot be taken mid-solve
    // — so it is taken on the grid and held.
    // Features are the **solve-time model dimensions**
    // ([`crate::lp::adaptive::instance::ModelDims`]) — the model this entry receives, post-presolve in
    // the presolved pipelines — computed in-process at the point the knob is set, identical to how
    // the training rows were measured. Unlike the two units above this one is not a basis hint: it
    // decides an `Options` member, so a routed solve runs against an amended *copy* and the carry
    // path never clones. The decision is surfaced on
    // [`Solution::adaptive_compound`](crate::lp::solution::Solution::adaptive_compound).
    pub adaptive_compound: Option<bool>,
    /// **The instance-adaptive dualize route.** When armed, the solve pipeline decides, per
    /// instance and from the presolved model's dimensions, whether the solve runs on the model as
    /// given or on its LP dual ([`dualize`](Self::dualize) forced on) —
    /// [`crate::lp::adaptive::instance::DualizeRoute`]. The same tri-state as
    /// [`adaptive_compound`](Self::adaptive_compound): `None` takes
    /// [`crate::lp::adaptive::instance::DUALIZE_DEFAULT`], `Some` is an explicit arm or stand-down. An
    /// explicit [`dualize`](Self::dualize) pin always wins over the route. Read through
    /// [`adaptive_dualize_enabled`](Self::adaptive_dualize_enabled), never directly. The decision
    /// is surfaced on [`Solution::adaptive_dualize`](crate::lp::solution::Solution::adaptive_dualize).
    pub adaptive_dualize: Option<bool>,
    /// **The instance-adaptive FT-chain route.** When armed, the solve entry decides, per instance,
    /// which refactor-clock × FT-update-scheme pair this model runs under: the shipped pair, the
    /// clock disarmed, or the append scheme ([`crate::lp::adaptive::instance::FtChainRoute`]). Each
    /// alternative is faster on node-shaped models and slower on dense ones, so the choice is made
    /// per instance.
    ///
    /// Features are the **solve-time model dimensions** ([`crate::lp::adaptive::instance::ModelDims`]),
    /// computed in-process at the point the knobs are set, identical to how the training rows
    /// were measured. The routed clock α reaches the factorization through
    /// [`Basis::set_refactor_clock_hint`](crate::lp::basis::Basis::set_refactor_clock_hint); the
    /// routed scheme reaches it through an amended copy of these options
    /// ([`ft_scheme_append`](Self::ft_scheme_append)), the same seam the slipstream route uses.
    /// The decision is surfaced on
    /// [`Solution::adaptive_ft_chain`](crate::lp::solution::Solution::adaptive_ft_chain).
    ///
    /// **Tri-state.** `None` (the default) is *unset* — the unit takes einheit's compiled default,
    /// [`crate::lp::adaptive::instance::FT_CHAIN_DEFAULT`]. `Some(true)`/`Some(false)` is an explicit
    /// setting that outranks it. Read it through
    /// [`adaptive_ft_chain_enabled`](Self::adaptive_ft_chain_enabled), never directly. The CLI
    /// exposes `lp.simplex.factorization.update.scheme = "auto"`, and an explicit `lp.simplex.factorization.rebuild.fill_clock`
    /// or `lp.simplex.factorization.update.scheme` (a pin on a routed knob itself) always wins over the route. Armed beside
    /// [`adaptive_refactor_clock`](Self::adaptive_refactor_clock), this route's α is the one that
    /// lands: it is applied after the clock route's.
    // **The instance-adaptive FT-chain route.** When armed, the solve entry decides, per
    // instance, which refactor-clock × FT-update-scheme pair this model runs under: the shipped
    // pair, the clock disarmed, or the append scheme
    // ([`crate::lp::adaptive::instance::FtChainRoute`]). The prize is a split both constants showed
    // on the Tempo cross-section — each wins the node-shaped leg and loses the dense one — whose
    // per-cell oracle reads 0.944 against the carry where neither constant reaches 0.99.
    pub adaptive_ft_chain: Option<bool>,
    /// **the slipstream size route.** When `true`, the solve entry decides from the solve-time
    /// model's shape ([`crate::lp::adaptive::instance::ModelDims`], post-presolve in the presolved
    /// pipelines) whether the slipstream configuration's two members engage, and **overwrites**
    /// [`slipstream_candidate_set`](Self::slipstream_candidate_set) and [`slipstream_sparse_basic_update`](Self::slipstream_sparse_basic_update) with that one
    /// decision — both on, or both back to their defaults.
    ///
    /// The sparse CHUZR's set maintenance is a fixed per-pivot cost, while the dense `0..m` scan it
    /// replaces grows with `m`. Below the break-even size the maintenance is not repaid; above it,
    /// it is. A route on size takes the sparse path only where it pays.
    ///
    /// **Routed out is the default, byte-for-byte** — the members return to their compiled defaults
    /// (both `false`, pinned by `carry_identity_is_pinned`), so a routed-out solve runs the same
    /// code the no-flag binary runs. The decision is surfaced on
    /// [`Solution::slipstream_by_size`](crate::lp::solution::Solution::slipstream_by_size) and echoed
    /// by the CLI as `stats.slipstream` (`0` off · `1` engaged · `2` armed-but-routed-out).
    ///
    /// **Default `false`
    /// (ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried)).**
    /// The route made no measurable difference once member 2 shipped unconditionally.
    /// `lp.simplex.method.dual.slipstream.mode = "by_size"` arms it.
    /// `lp.simplex.method.dual.slipstream.mode = "off"` returns both members to their compiled
    /// defaults — member 2's default is `true`, so turning the fold off is spelled
    /// `lp.simplex.method.dual.slipstream.sparse_basic_update = "off"`.
    /// `lp.simplex.method.dual.slipstream.mode = "always"` runs the unrouted configuration, and an explicit
    /// member flag (`lp.simplex.method.dual.slipstream.candidate_set`,
    /// `lp.simplex.method.dual.slipstream.sparse_basic_update`, or either negation) pins the knob and
    /// disarms the route, the same explicit-knob-wins rule the other instance-adaptive units hold.
    ///
    /// **Not tri-state**, unlike the two `adaptive_*` units above, and deliberately so: those route
    /// a knob that has a shipped value either way, so they need a default of their own to be unset
    /// against. This one routes *whether otherwise-off members engage at all* — with the members at
    /// their compiled defaults there is nothing for it to decide, so a separate "unset" state would
    /// name a configuration that cannot differ from `false`. That is why turning the route on was a
    /// single flip of THIS field with both member defaults left at `false`: the configuration is
    /// "let the route decide", and the members stay reachable as explicit pins.
    // **Not tri-state**, unlike the two `adaptive_*` units above, and deliberately so: those route
    // a knob that has a shipped value either way, so they need a default of their own to be
    // unset against. This one routes *whether an otherwise-off arm engages at all* — with the
    // members at their compiled defaults there is nothing for it to decide, so a separate "unset"
    // state would name a configuration that cannot differ from `false`. That is why promotion was
    // a single flip of THIS field with both member defaults left at `false`: the shipped
    // configuration is "let the route decide", and the members stay reachable as explicit pins.
    // **slipstream increment 6 — the size route.** When `true`, the solve entry decides from
    // the solve-time model's shape ([`crate::lp::adaptive::instance::ModelDims`], post-presolve in the
    // presolved pipelines) whether the slipstream configuration's two members engage, and
    // **overwrites** [`slipstream_candidate_set`](Self::slipstream_candidate_set) and [`slipstream_sparse_basic_update`](Self::slipstream_sparse_basic_update) with
    // that one decision — both on, or both back to the carry.
    //
    // The prize is the 20-cycle gate's split verdict: the unrouted arm wins the Cruise
    // cross-section (0.9840) with its node leg a formal WIN at both tiers, and loses formally on
    // the small-model legs, because the sparse CHUZR's set maintenance is a fixed per-pivot cost
    // while the dense `0..m` scan it replaces grows with `m`. Below the break-even the maintenance
    // is not repaid; above it, it is. A route on size collects the wins without the losses, and
    // the re-gate confirmed it does: **Cruise 0.9841 with no formal leg LOSS at either tier**.
    //
    // **Routed OUT is the carry, byte-for-byte** — the members return to their compiled defaults
    // (both `false`, pinned by `carry_identity_is_pinned`), so a routed-out solve
    // runs the same code the no-flag binary runs. The decision is surfaced on
    // [`Solution::slipstream_by_size`](crate::lp::solution::Solution::slipstream_by_size) and echoed by the
    // CLI as `stats.slipstream` (`0` off · `1` engaged · `2` armed-but-routed-out).
    //
    // **Default `false` (ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried)).** The route is not carried:
    // re-measured on Tempo against the routed carry it reads 1.0015 vs that run's own split-half
    // null [0.9925, 1.0076], p = 0.637 — a wash. Its win had been member 2, which now ships
    // unconditionally and sits outside the route entirely. `lp.simplex.method.dual.slipstream.mode = "by_size"` arms it for an A/B arm.
    // `lp.simplex.method.dual.slipstream.mode = "off"` returns both members to their compiled defaults, which is NO LONGER the
    // pre-flip carry — member 2's default is now `true`, so that is spelled `lp.simplex.method.dual.slipstream.sparse_basic_update = "off"`.
    // `lp.simplex.method.dual.slipstream.mode = "always"` runs the unrouted arm (the A/B arm of the increment-1..5 gates), and an
    // explicit member flag (`lp.simplex.method.dual.slipstream.candidate_set`, `lp.simplex.method.dual.slipstream.sparse_basic_update`, or either negation) pins the knob and
    // disarms the route, the same explicit-knob-wins rule the other instance-adaptive units hold.
    pub slipstream_by_size: bool,
    /// **The callbacks** ([`Callbacks`]): observers and controllers handed a [`Progress`] report
    /// at every refactorization of a running simplex phase and once at the end of each phase,
    /// never per pivot. Empty (the default) reports nothing, and the solve pays one `Option` test
    /// per refactorization and phase boundary. An observer only reads, so a solve takes the same
    /// pivots to the same answer with or without one; a controller may stop the solve, which then
    /// ends as a time limit would, with [`StopReason::Stopped`](crate::lp::StopReason::Stopped). Warm
    /// re-solves on the persistent handle do not report. Functional API for a caller's display and
    /// control, not a measurement counter, so it is not behind a feature.
    pub callbacks: Callbacks,
}

impl Options {
    /// The primal loops' entering-variable rule for one solve:
    /// [`primal_pricer`](Self::primal_pricer)'s when set, Devex otherwise.
    pub(crate) fn primal_pricing(&self) -> Box<dyn crate::lp::pricing::Pricing + Send> {
        match &self.primal_pricer {
            Some(factory) => factory.make(),
            None => Box::new(crate::lp::Devex::new()),
        }
    }

    /// The primal loops' ratio test for one solve: [`primal_ratio_rule`](Self::primal_ratio_rule)'s
    /// when set, [`primal_ratio_test`](Self::primal_ratio_test)'s otherwise.
    pub(crate) fn primal_ratio(&self) -> Box<dyn crate::lp::ratio_test::RatioTest + Send> {
        match &self.primal_ratio_rule {
            Some(factory) => factory.make(),
            None => self.primal_ratio_test.rule(),
        }
    }

    /// Whether the instance-adaptive DSE-recompute route runs: an explicit
    /// [`adaptive_dse_batch`](Self::adaptive_dse_batch) setting wins in either direction, otherwise
    /// einheit's compiled default ([`crate::lp::adaptive::instance::DSE_BATCH_DEFAULT`]) decides.
    ///
    /// This is the single option-resolution site for the unit — the solve entry consults it, never
    /// the raw field, so the rule cannot drift between call sites. Every instance-adaptive unit
    /// gets the same accessor shape and its own default constant, and a unit's default changes only
    /// by an ADR.
    // This is the single option-resolution site for the unit — the solve entry consults it, never
    // the raw field, so the rule cannot drift between call sites. Every instance-adaptive unit
    // gets the same accessor shape and its own default constant, and a unit's default flips only
    // by an ADR recording a ship-gate win, exactly as any other lever earns its default.
    #[must_use]
    pub fn adaptive_dse_batch_enabled(&self) -> bool {
        self.adaptive_dse_batch
            .unwrap_or(crate::lp::adaptive::instance::DSE_BATCH_DEFAULT)
    }

    /// Whether the instance-adaptive refactorize-clock route runs — the same shape as
    /// [`adaptive_dse_batch_enabled`](Self::adaptive_dse_batch_enabled), over
    /// [`crate::lp::adaptive::instance::REFACTOR_CLOCK_DEFAULT`].
    #[must_use]
    pub fn adaptive_refactor_clock_enabled(&self) -> bool {
        self.adaptive_refactor_clock
            .unwrap_or(crate::lp::adaptive::instance::REFACTOR_CLOCK_DEFAULT)
    }

    /// Whether the instance-adaptive dual-pricer route runs — the same shape as
    /// [`adaptive_dse_batch_enabled`](Self::adaptive_dse_batch_enabled), over
    /// [`crate::lp::adaptive::instance::COMPOUND_DEFAULT`].
    #[must_use]
    pub fn adaptive_compound_enabled(&self) -> bool {
        self.adaptive_compound
            .unwrap_or(crate::lp::adaptive::instance::COMPOUND_DEFAULT)
    }

    /// Whether the instance-adaptive dualize route runs — the same shape as
    /// [`adaptive_compound_enabled`](Self::adaptive_compound_enabled), over
    /// [`crate::lp::adaptive::instance::DUALIZE_DEFAULT`].
    #[must_use]
    pub fn adaptive_dualize_enabled(&self) -> bool {
        self.adaptive_dualize
            .unwrap_or(crate::lp::adaptive::instance::DUALIZE_DEFAULT)
    }

    /// Whether the instance-adaptive FT-chain route runs — the same shape as
    /// [`adaptive_dse_batch_enabled`](Self::adaptive_dse_batch_enabled), over
    /// [`crate::lp::adaptive::instance::FT_CHAIN_DEFAULT`].
    #[must_use]
    pub fn adaptive_ft_chain_enabled(&self) -> bool {
        self.adaptive_ft_chain
            .unwrap_or(crate::lp::adaptive::instance::FT_CHAIN_DEFAULT)
    }
}

impl Default for Options {
    fn default() -> Self {
        // Defaults match the reference solvers' simplex tolerances (HiGHS/SCIP use 1e-7).
        //
        // **The carry is the dual + DSE + cheaper-arm (since 2026-06-19)**, with
        // positive-edge (since 2026-06-19), BFRT, Adaptive phase-1,
        // sustain, and residual-gated scaling all armed. Pluggability Phase 1 relocated the
        // dual tuning levers into [`DualConfig`] (each sub-config's `Default` is the carry arm the ABBA
        // measured), so the composition below reads as coarse selectors + `DualConfig::default()`; the
        // full field-by-field carry values are asserted in `carry_identity_is_pinned`. Flipping any
        // sub-config field off its carry value, or a selector back to the primal/Dantzig arm, reverts
        // toward the old carry — the choice stays pluggable (ADR 0002 (Pluggable strategies)).
        Self {
            feasibility_tol: 1e-7,
            optimality_tol: 1e-7,
            max_iters: 1_000_000,
            time_limit: None,
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual_pricer: None,
            primal_pricer: None,
            primal_ratio_rule: None,
            reopt_edge_weight: ReoptEdgeWeight::Inherit,
            primal_price_maintained: false,
            primal_long_step: false,
            primal_inherit_weights: false,
            primal_rhs_perturb_base: 0.0,
            primal_perturb_at_entry: true,
            primal_steepest_edge: false,
            reopt_dual_form: ReoptDualForm::Auto,
            reopt_dual_long_step: true,
            reopt_dual_inherit_weights: true,
            reopt_dual_perturb: true,
            reopt_dual_steepest_edge: false,
            reopt_dual_steepest_unit_seed: false,
            reopt_pivot_budget: false,
            reopt_pivot_budget_ratio: REOPT_PIVOT_BUDGET_RATIO,
            // ADR 0223 (a long warm child restarts from the root's basis where it starts closer).
            reopt_root_restart: true,
            reopt_tau_guard: false,
            reopt_tau_guard_min_pivots: REOPT_TAU_GUARD_MIN_PIVOTS,
            dual_phase1: DualPhase1Mode::BoundFlip,
            // Adaptive (max(ntot, 5000) abandon window) is the default — promoted on the Sprint
            // cross-section ABBA (within-run B/A wall SGM 0.8556, the win entirely csched007's 2.26×,
            // every Flats member byte-identical). Conservative (max(ntot, 20000)) stays selectable.
            boundflip_pace: Phase1Strategy::Adaptive,
            // The dual carry's strategy tuning — DSE smart-refresh + sustain armed, BFRT
            // armed, positive-edge armed at psi 0.5; every sweep seam `None` ⇒ the
            // compiled const (production stays compile-time, byte-identical). See `DualConfig::default`.
            dual: DualConfig::default(),
            // opt-in (default off) — NOT bit-identical, measure-first oracle-gated lever.
            u_back_column_scatter: false,
            // the append Forrest-Tomlin-update scheme is a default-off race arm — the carry's bump
            // retriangularization ships until the chain-curve micro-gate + Sprint ship-gate say
            // otherwise.
            ft_scheme_append: false,
            // ADR 0074 (the packed FT-update scheme is the shipped default);
            // `lp.simplex.factorization.update.scheme = "carry"` is the pre-flip carry.
            ft_scheme_packed: true,
            // Commit B + consumption-aware guard: PROMOTED together as one configuration
            // (ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)). The paired config won the ship-gate two-binary ABBA — Sprint B/A 0.9957,
            // Cruise B/A 0.9894, iteration-identical — recovering Commit B's dense-leg regression
            // (ran14x18-disj-8 +5.8% → wash). Both are byte-identical to the prior carry (the
            // refactor-gate full tier certifies the goldens are unchanged), so this flip is a pure
            // mechanical win. The old carry stays reachable for a future A-arm via
            // `--set lp.simplex.factorization.update.column_driven.enabled=false --set lp.simplex.factorization.update.column_driven.consumption_guard=false` (default-flip-drift-trap-16).
            // ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry): the BFRT flip FTRAN routes sparsely. Promoted with the paired
            // `u_row_growth = 2` on Sprint 0.9938 / Cruise 0.9871 together, each also winning
            // alone. NOT byte-identical (support-order fold reassociates); same optimum on every
            // gate cell. Old carry: `lp.simplex.method.dual.ratio_test.flip_sparse = false`.
            long_step_flip_sparse: true,
            // ADR 0032 (the DSE weight sweep rides the entering column's support instead of scanning `0..m`): the DSE weight sweep visits the entering column's support instead
            // of scanning 0..m. Bit-identical — objective AND iteration count match, goldens
            // unchanged. Old carry: `lp.simplex.method.dual.pricing.steepest.sweep_sparse = false`.
            steepest_sweep_sparse: true,
            // ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75): row-wise accumulate PRICE, column sweep only above 0.75 (the same density
            // switch HiGHS uses to pick its own PRICE technique). Old carry: `lp.simplex.method.dual.price_accumulate = false`.
            price_accumulate: true,
            // slipstream member 2: the sparse x_B fold, PROMOTED to the default and no longer
            // routed. Tempo 0.9722 vs the run's own split-half null [0.9932, 1.0062], p = 0.000,
            // 39/39 cells same optimum at IDENTICAL iteration counts; dense 0.9546, stochastic
            // 0.8949 and network 0.8923 each a formal leg WIN, no leg a LOSS.
            //
            // It was gated behind the size route because it shipped paired with member 1, whose
            // set maintenance is a fixed per-pivot cost needing a break-even. This one has no
            // fixed cost — it rides `col_support`, which the entering-column FTRAN already
            // computes — so there is nothing for a size gate to protect against, and the pairing
            // was denying it on every model below member 1's break-even. Measured three ways on
            // the same tier: fold alone everywhere 0.9722, both members everywhere 0.9921, and
            // neither with the route armed 1.0015 (a wash, p = 0.637).
            // `lp.simplex.method.dual.slipstream.sparse_basic_update = "off"` is the pre-flip carry, the A arm of any re-race.
            slipstream_sparse_basic_update: true,
            // The slipstream size route, DISARMED in the carry. It was promoted on a Cruise
            // 0.9841 cross-section when it gated both members together; re-measured on Tempo
            // against today's carry it reads 1.0015 vs null [0.9925, 1.0076], p = 0.637 — a wash,
            // earning nothing. Its win had been member 2, which now ships unconditionally above,
            // and what remains to route is member 1, whose fixed per-pivot cost the route was
            // built to gate. `lp.simplex.method.dual.slipstream.mode = "by_size"` re-arms it; `lp.simplex.method.dual.slipstream.candidate_set` pins member 1 alone.
            //
            // The route was fitted 2026-08-12 and the carry has moved underneath it since,
            // including in the x_B path its members touch. A break-even is a statement about the
            // carry it was fitted against.
            slipstream_by_size: false,
            column_driven_update: true,
            // the relaxed live-nnz patch guard, effective because column_driven_update is now on
            // (the every-update consumer it is tuned for). No-op if that is turned back off.
            column_driven_consumption_guard: true,
            // ADR 0036 (the maintained column store is labelled by anchor, not by U-position): the anchored column store is PROMOTED to the default.
            // Bit-identical (iteration counts identical on all 26 ABBA cells), Sprint 0.9710 and
            // Cruise 0.9659, both p=0.000 against the run's own split-half null, no leg a LOSS.
            // Old carry: `lp.simplex.factorization.update.column_driven.anchor = false`.
            column_driven_anchor: true,
            // ADR 0038 (the shifted-row append rides the elimination's walk): the shifted-row append off elim's walk is PROMOTED to the default.
            // Bit-identical (iteration counts identical on all 26 ABBA cells), Cruise 0.9936 and
            // Sprint 0.9967 against each run's own split-half null, no leg reading LOSS.
            // Old carry: `lp.simplex.factorization.shift_in_elimination = false`.
            shift_in_elimination: true,
            // index-driven CHUZR — byte-identical opt-in, off until the ABBA verifies.
            slipstream_candidate_set: false,
            row_choice_cutoff_list: true,
            // ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and
            // its band in a reserve): promoted 2026-09-14 on a Tempo cross-section of 0.9924 at
            // identical pivot paths on 39/39 cells.
            row_choice_lean_list: true,
            // ADR 0075 (the maintained-violation CHUZR sweep is the shipped default)
            // — the full-scan sweep reads the maintained gap array beside the weight. Byte-identical
            // to the gather sweep; Tempo B/A 0.9722 with every leg under 1.00.
            // Old carry: `lp.simplex.method.dual.row_choice.sweep = "gather"`.
            row_choice_sweep: ChuzrSweep::Maintained,
            // ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause): the synthetic phase-1 stall budget is PROMOTED to the default.
            // Sprint 0.8208 and Cruise 0.8765 within-run against the shipped carry, no leg a formal
            // LOSS at either tier, every cell Optimal, and the non-grinding cells byte-identical.
            // Old carry: `lp.simplex.method.dual.phase1.stall_budget = false`.
            phase1_stall_budget: true,
            boundflip_seat_resync: true, // ADR 0048 (the phase-1 seat resync is the default)
            // Off in the carry until it wins the ship-gate.
            costshift_strip_recompute: false,
            // ADR 0049: the post-handoff pace check is the default (Cruise 0.9199,
            // Sprint 0.9493, 22/22 obj_ok). Old carry: `lp.simplex.method.dual.phase1.pace_check = false`.
            phase1_pace_check: true,
            // ADR 0050 (the pace check's window arms off the census peak): the peak-armed window is the default (Cruise 0.9172, Sprint
            // 0.9721, 22/22 obj_ok). Old carry: `lp.simplex.method.dual.phase1.pace_peak_arming = false`.
            phase1_pace_peak_arming: true,
            // census route — off in the carry until it wins the ship-gate.
            phase1_auto_shift_share: None,
            // the cost-shift path strips its shift dual-side. Cost-shift-path-only — the
            // bound-flip carry never shifts phase-1 costs. `lp.simplex.method.dual.phase1.costshift.strip = false` is the
            // pre-one-shot strip.
            costshift_strip: true,
            // ADR 0076 (the primal pricing screens fixed nonbasics): Tempo 0.9905 at 16 cycles,
            // Sprint 0.9884, same optimum everywhere. Old carry: `lp.simplex.method.primal.fixed_screen = false`.
            primal_fixed_screen: true,
            // ADR 0019 (the class-routed entering-column FTRAN is the default): the class-routed entering-column FTRAN is ARMED — promoted on the
            // post-re-race (Sprint ship-gate B/A 0.9955/0.9945 across two independent runs,
            // node leg 0.876). `lp.simplex.solves.ftran_col_routing = false` reaches the pre-flip carry.
            ftran_col_routing: true,
            // Sampled col-class observation is OFF: the time-strided carry ships until the
            // sampled scheme wins the gate. Same scan budget, so the arms differ only in which
            // direction the stride runs.
            density_sampling: false,
            // ADR 0020 (the alpha cross-check is the dual spine's drift signal): the alpha cross-check drift signal is ARMED — promoted on the
            // Sprint ship-gate (B/A 0.9609, all ten cells < 1). `lp.simplex.solves.drift_check = false`
            // reaches the pre-flip residual-sweep carry.
            drift_check: true,
            // Threshold-pivoting escalation on numerical trouble — off until it wins the ship-gate.
            pivot_threshold_escalation: false,
            // Test-only seams: both `None` in production (the correctness gate sets them per-test).
            debug: DebugSeams::default(),
            // ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): presolve default flipped Auto@2000 → On (a sanctioned revisit —
            // the reduction set changed materially, the medium-tier regression is gone). The default
            // presolver is `DefaultPresolve::shipped()` (aggressive + gate), see `solve_with_presolve`.
            presolve: PresolveMode::On,
            dualize: false,
            dualize_loop: DualizeLoop::Dual,
            // The Harris test is the default: under the exact minimum ratio the primal that
            // cleans up after the dual pivoted on entries of 1e-6 in columns of 1e9 at a
            // degenerate vertex, and a node LP of a search ended on a singular basis.
            primal_ratio_test: PrimalRatioTest::Harris,
            // the residual-conditioning-gated geometric-mean scaling is ARMED in the carry
            // (default-on) — promoted on a verified Sprint cross-section win (ON B/A
            // wall SGM 0.8069, 19% faster; the win entirely csched007's ~4× at 6034→2638 iters,
            // same optimum). The gate (`GeometricMean` residual bar 64) fires only where scaling
            // delivers a well-conditioned matrix — csched007 + the node-LP members — and DECLINES
            // the rest (greenbea/25fv47/scfxm2/degen3/…) **byte-identical to the unscaled carry**, so
            // the flip moves no Flats fingerprint. `lp.simplex.scaling.enabled = false` is the
            // explicit off-switch.
            scale: true,
            // the primal start-construction crash is a default-off race component (the
            // node-shape method race, charter). The dual carry never reads it; the no-crash
            // primal is byte-identical. `lp.simplex.method.primal.start_crash` arms it under `lp.simplex.method.use = "primal"`.
            start_crash: false,
            // increment 2: the node-shape selector is a default-off routing policy (carry
            // sacrosanct). Off, `solve` never scans and dispatches exactly as before.
            method_by_shape: false,
            // the narrow-reopt DSE routing bar is OFF — warm re-solves keep the shipped
            // batched recompute default until the MILP per-lever gate earns the flip.
            dse_reopt_per_row_below: None,
            // x_B resync cadence: `None` ⇒ the compiled consts (`XB_RESYNC_MARGIN` 10,
            // `XB_RESYNC_PERIOD` 64), so the shipped build is byte-identical to the pre-seam carry.
            resync_margin_pivots: None,
            resync_period_pivots: None,
            resync_margin_adaptive: true,
            resync_quiet_share: None,
            resync_skip_cap: None,
            resync_period_adaptive: false,
            rebuild_on_drift: false,
            rebuild_work_clock: None,
            rebuild_amortized_clock: true,
            // // the tri-state instance-adaptive units are UNSET — each takes its
            // compiled default constant, today `false` for all three, so the shipped build runs no
            // per-instance routing through them. `Some(_)` pins a unit explicitly either way.
            adaptive_dse_batch: None,
            adaptive_refactor_clock: None,
            adaptive_compound: None,
            adaptive_dualize: None,
            adaptive_ft_chain: None,
            // no callbacks: a solve reports nothing.
            callbacks: Callbacks::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // **abandon-window policy.** The window is `max(ntot, floor)`: never below the instance's own
    // `ntot`, a positive floor on a tiny instance, and the lever only ever *lowers* the
    // small-instance floor — the two strategies agree once `ntot` dominates. The floors themselves
    // are tuned values and are not pinned here.
    #[test]
    fn abandon_window_floors_and_shape() {
        use Phase1Strategy::{Adaptive, Conservative};
        // csched007, 25fv47, sct2 and a large instance.
        for ntot in [2_109usize, 2_392, 8_036, 30_000, 1_000_000] {
            for s in [Conservative, Adaptive] {
                assert!(
                    s.abandon_window(ntot) >= ntot as u64,
                    "{s:?} below ntot {ntot}"
                );
            }
            assert!(
                Adaptive.abandon_window(ntot) <= Conservative.abandon_window(ntot),
                "the lever must never widen the carry's window (ntot {ntot})"
            );
        }
        for s in [Conservative, Adaptive] {
            assert!(s.abandon_window(0) > 0, "{s:?} has no small-instance floor");
            // Far above both floors the `ntot` term decides.
            assert_eq!(s.abandon_window(1_000_000), 1_000_000);
        }
        // 25fv47 (the byte-identity binding case): its post-handoff loop converges at 2833, which must
        // stay *below* the lever window so it never abandons (stays byte-identical to the carry).
        assert!(Adaptive.abandon_window(2_392) > 2_833);
    }

    /// Each destructure **has no `..`** — at *every* level (the outer [`Options`], the nested
    /// [`DualConfig`] / [`DseConfig`] / [`DualRatioConfig`] / [`PositiveEdgeConfig`] / [`DebugSeams`]) —
    /// so *adding a field anywhere in the config tree fails to compile here* until the pin covers it
    /// (the whole point).
    ///
    /// This is the **value** half of the guardrail. Its partner landed in Phase 5:
    /// `tests/it/carry_composition_pin.rs` pins the *component identity* these selectors resolve to, read
    /// off the components that executed. Both are needed because either can move alone — `edge_weight`
    /// the selector and the dual pricer it resolves to are different things.
    ///
    /// **What neither half covers:** a factorization knob that is a runtime setter on the `Basis`
    /// rather than an `Options` field — `SparseLu::set_btran_cost_model` is set straight from a CLI
    /// flag, so it is outside this exhaustive destructure *and* outside the type-level pin, even though
    /// it is explicitly not bit-identical (it re-routes BTRAN, changing the pivot order). Folding those
    /// setters into a construction `Config` is what closes the hole — `TODO`.
    // **Carry-identity pin — pluggability Phase 0, updated for Phase 1.** ONE exhaustive
    // assertion that every `Options::default()` field resolves to the *shipped carry* — the
    // dual+DSE+bound-flip+Adaptive+BFRT+positive-edge+sustain+scaling arm.
    // It consolidates the scattered default tripwires into a single pin so a silent flip of
    // *any* default is caught here, independent of any solve.
    #[test]
    fn carry_identity_is_pinned() {
        let Options {
            feasibility_tol,
            optimality_tol,
            max_iters,
            time_limit,
            driver,
            edge_weight,
            dual_pricer,
            primal_pricer,
            primal_ratio_rule,
            reopt_edge_weight,
            primal_price_maintained,
            primal_long_step,
            primal_inherit_weights,
            primal_rhs_perturb_base,
            primal_perturb_at_entry,
            primal_steepest_edge,
            reopt_dual_form,
            reopt_dual_long_step,
            reopt_dual_inherit_weights,
            reopt_dual_perturb,
            reopt_dual_steepest_edge,
            reopt_dual_steepest_unit_seed,
            reopt_pivot_budget,
            reopt_pivot_budget_ratio,
            reopt_root_restart,
            reopt_tau_guard,
            reopt_tau_guard_min_pivots,
            dual_phase1,
            boundflip_pace,
            dual:
                DualConfig {
                    dse:
                        DseConfig {
                            recompute_interval,
                            smart_refresh,
                            sustain,
                            accept_ratio,
                            divergence_max,
                            max_rechoose_per_row,
                            sustain_min_rows,
                            abandon,
                            exact_on_accept,
                        },
                    ratio:
                        DualRatioConfig {
                            bound_flip,
                            pivot_growth,
                            movability_screen,
                            small_pivot_rel,
                            unresolved_pivot,
                            crossing_cap,
                            absorb_first_group_before_sort,
                        },
                    positive_edge:
                        PositiveEdgeConfig {
                            enabled: positive_edge_enabled,
                            psi: positive_edge_psi,
                        },
                    perturb,
                    perturb_on_boundflip_phase1,
                    perturb_before_phase1,
                    perturb_warm_at_entry,
                    perturb_scope,
                    perturb_multiplier,
                    absorb_crossings,
                    absorb_gate,
                    absorb_once,
                    absorb_bounded,
                    absorb_collect_sparse,
                },
            u_back_column_scatter,
            ft_scheme_append,
            ft_scheme_packed,
            long_step_flip_sparse,
            steepest_sweep_sparse,
            price_accumulate,
            slipstream_sparse_basic_update,
            column_driven_update,
            column_driven_consumption_guard,
            column_driven_anchor,
            shift_in_elimination,
            slipstream_candidate_set,
            row_choice_cutoff_list,
            row_choice_lean_list,
            row_choice_sweep,
            phase1_stall_budget,
            boundflip_seat_resync,
            costshift_strip_recompute,
            phase1_pace_check,
            phase1_pace_peak_arming,
            phase1_auto_shift_share,
            costshift_strip,
            primal_fixed_screen,
            ftran_col_routing,
            density_sampling,
            drift_check,
            pivot_threshold_escalation,
            debug:
                DebugSeams {
                    dual_bland_iters,
                    bound_flip_abandon_floor,
                    drift_alpha_tol,
                    phase1_stall_cap: phase1_stall_cap_seam,
                    pace_check_consts,
                },
            presolve,
            dualize,
            dualize_loop,
            primal_ratio_test,
            scale,
            start_crash,
            method_by_shape,
            dse_reopt_per_row_below,
            resync_margin_pivots,
            resync_period_pivots,
            resync_margin_adaptive,
            resync_quiet_share,
            resync_skip_cap,
            resync_period_adaptive,
            rebuild_on_drift,
            rebuild_work_clock,
            rebuild_amortized_clock,
            adaptive_dse_batch,
            adaptive_refactor_clock,
            adaptive_compound,
            adaptive_dualize,
            adaptive_ft_chain,
            slipstream_by_size,
            callbacks,
        } = Options::default();

        // Numerics + resource caps.
        assert_eq!(feasibility_tol, 1e-7);
        assert_eq!(optimality_tol, 1e-7);
        assert_eq!(max_iters, 1_000_000);
        assert_eq!(time_limit, None);
        // Coarse structural selectors — the dual+DSE+bound-flip+Adaptive carry.
        assert_eq!(driver, Driver::Dual);
        assert_eq!(edge_weight, EdgeWeightMode::DualSteepestEdge);
        assert!(dual_pricer.is_none());
        assert!(primal_pricer.is_none() && primal_ratio_rule.is_none());
        // the warm child's pricer — the parent's steepest-edge weights, re-established exactly
        // on a restored entry (ADR 0093 (a warm child inherits its parent's steepest-edge weights), the field's rule); `devex` is the off-switch, ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s
        // fresh Devex framework on every child.
        assert_eq!(reopt_edge_weight, ReoptEdgeWeight::Inherit);
        // the warm child's form — the model as given; the small-basis child (the parent's basis
        // carried onto the LP dual) is a rung-1 variant behind `lp.simplex.dive.dual_form.mode = "on"`.
        assert_eq!(reopt_dual_form, ReoptDualForm::Auto); // the route — ADR 0105 (a warm child on a tall model is raced onto the dual form)
        // the primal driver's maintained pricing — off on the carry (its primal cleanup runs the
        // recompute-per-pivot path); the small-basis child arms it for its own solves.
        assert!(!primal_price_maintained);
        // the primal driver's long-step ratio test — off on the carry; the small-basis child arms
        // it over its z-pairs, and its own switch defaults to on (inert while the form is off).
        assert!(!primal_long_step);
        assert!(reopt_dual_long_step);
        // the primal pricer's inherited frame — off on the carry; the small-basis child arms it,
        // and its own switch defaults to on (inert while the form is off).
        assert!(!primal_inherit_weights);
        assert!(reopt_dual_inherit_weights);
        // the primal driver's right-hand-side perturbation — off on the carry (base 0); the
        // small-basis child hands the base it computes from the primal, and its own switch
        // defaults to on (inert while the form is off).
        assert_eq!(primal_rhs_perturb_base, 0.0);
        // the primal's bound widening at phase-2 entry — on (ADR 0289, the primal widens its basic
        // bounds at phase-2 entry by default); the stall widening stays for a later stall.
        assert!(primal_perturb_at_entry);
        assert!(reopt_dual_perturb);
        // exact primal steepest edge — off on the carry (the primal cleanup prices on Devex), and
        // off inside the small-basis child too: refused at rung 0, kept as a race arm.
        assert!(!primal_steepest_edge);
        assert!(!reopt_dual_steepest_edge);
        assert!(!reopt_dual_steepest_unit_seed);
        // the warm child's pivot budget (a Devex child aborted at the root's pivot count and
        // re-entered on steepest-edge) — off until the Tempo ABBA decides it.
        assert!(!reopt_pivot_budget);
        // the budget's size, as a fraction of the root's own pivot count; 1.0 is the ADR 0085 (a Devex child that spends the root's pivots re-enters on steepest-edge)
        // shipped meaning of `lp.simplex.dive.pivot_budget = "on"`.
        assert_eq!(reopt_pivot_budget_ratio, REOPT_PIVOT_BUDGET_RATIO);
        // the warm child's root restart (a steepest-edge child that spends the root's pivot
        // count goes on from the root's basis where that starts closer) — on since ADR 0223 (a
        // long warm child restarts from the root's basis where it starts closer).
        assert!(reopt_root_restart);
        // the warm child's τ-cost guard — off: measured on the 22 dives, no density criterion
        // separates the one cell it exists for (neos-1122047, Devex 2.3× cheaper at the same
        // path) from the cells inherited steepest-edge wins by 2–5× with the same τ densities;
        // it stays a race arm behind `lp.simplex.dive.tau_guard = "on"`. Its settle is the sensor's own.
        assert!(!reopt_tau_guard);
        assert_eq!(reopt_tau_guard_min_pivots, REOPT_TAU_GUARD_MIN_PIVOTS);
        assert_eq!(dual_phase1, DualPhase1Mode::BoundFlip);
        assert_eq!(boundflip_pace, Phase1Strategy::Adaptive);
        // Dual DSE pricer tuning — smart-refresh + sustain armed; sweep seams `None` =
        // the compiled const (production stays compile-time).
        assert_eq!(recompute_interval, None);
        assert!(smart_refresh); // cheaper-armed
        assert!(sustain); // sustain promoted to the carry (verified Sprint ABBA v2 ON 0.9202)
        assert_eq!(accept_ratio, None);
        assert_eq!(divergence_max, None);
        assert_eq!(max_rechoose_per_row, None);
        assert_eq!(sustain_min_rows, None);
        // slipstream member 3 — the DSE abandonment switch, off in the carry (raced in the arm).
        assert!(!abandon);
        // ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) exact-on-accept — the accepted row's weight replaced by its exact norm before
        // the recurrence consumes it (the same write HiGHS makes in its own row-choice step). PROMOTED on the Cruise ship-gate
        // (0.8670, 22/22 same optimum); `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false` selects the pre-flip carry.
        assert!(exact_on_accept);
        // Dual ratio test — BFRT armed, large-alpha band off.
        assert!(bound_flip); // /BFRT armed
        assert_eq!(pivot_growth, None);
        // relative small-pivot rejection — the carry: a chosen pivot below 1e-9 of its
        // row's largest entry is refused (the relative pivot-growth floor). `lp.simplex.method.dual.ratio_test.small_pivot_rel =
        // "off"` is the pre-fix carry (vol1's 16-repair loop).
        assert_eq!(small_pivot_rel, Some(DUAL_SMALL_PIVOT_REL));
        // a pivot below the resolution of its entering column is refused;
        // `lp.simplex.method.dual.ratio_test.unresolved_pivot = false` takes it.
        assert!(unresolved_pivot);
        // the crossing cap — a default-off race arm (`lp.simplex.method.dual.ratio_test.crossing_cap`); the carry lets a
        // passed candidate cross by a full tolerance per pivot.
        assert!(!crossing_cap);
        // ADR 0100 (the first group's stop is decided before the heap is built): the first group's absorption stop is decided before the heap is built;
        // `lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort = false` reaches the carry's walk.
        assert!(absorb_first_group_before_sort);
        // movability screen — PROMOTED to the carry (ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))). Ship-gate ABBA won both tiers
        // (Sprint 0.9099, Cruise 0.9452, every cell obj_ok); the first lever in the factor-1.3
        // campaign to move the COUNT lane (greenbea 3326 → 2611 iterations). Ships with a known,
        // measured loss class on the node leg whose cause is the test's per-candidate load cost, not
        // the mechanism — a follow-up that rides data the candidate loop already holds removes it.
        assert!(movability_screen);
        // dual positive edge — armed at the verified psi.
        assert!(positive_edge_enabled);
        assert_eq!(positive_edge_psi, Some(0.5));
        // dual phase-2 cost perturbation — opt-in, off (DSE turns it on via the driver path).
        assert!(!perturb);
        // perturbation on the bound-flip path — PROMOTED (ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)): Cruise 0.9246 within-run
        // vs the ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) carry, Sprint 0.9978, same optimum on every cell; the pilot87 `Infeasible`
        // that shadowed it was presolve's, not this lever's.
        assert!(perturb_on_boundflip_phase1);
        // the perturbation's timing — the carry perturbs at the handoff; perturbing before the
        // synthetic phase 1 (the published timing, `lp.simplex.method.dual.perturbation.before_phase1`) races default-off.
        assert!(!perturb_before_phase1);
        // the entry-time WARM perturbation — the carry gates it on the child's distance from
        // optimality; applying it unconditionally (`lp.simplex.method.dual.perturbation.warm_entry`) races default-off.
        assert!(!perturb_warm_at_entry);
        // the perturbation's scope — the carry is the seat-directed nonbasic-only form; the
        // published every-structural form (`lp.simplex.method.dual.perturbation.scope = "all"`) races behind the seam.
        assert_eq!(perturb_scope, PerturbScope::Nonbasic);
        // the perturbation magnitude probe — the carry is HiGHS's base, multiplier 1.
        assert_eq!(perturb_multiplier, 1.0);
        // per-pass absorption of BOXED crossings — PROMOTED to the carry (ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute), Tempo 0.8571,
        // every cell the same optimum). `lp.simplex.method.dual.ratio_test.absorb.crossings = false` is the pre-promotion arm.
        assert!(absorb_crossings);
        // the storm gate on the absorption — a default-off race arm (`lp.simplex.method.dual.ratio_test.absorb.gate = "storm"`)
        assert_eq!(absorb_gate, AbsorbGate::Always);
        // absorb-once — a default-off race arm (`lp.simplex.method.dual.ratio_test.absorb.once`)
        assert!(!absorb_once);
        assert!(!absorb_bounded);
        // ADR 0101: the absorption walks only what can have crossed;
        // `lp.simplex.method.dual.ratio_test.absorb.collect_sparse = false` reaches the carry's support walks.
        assert!(absorb_collect_sparse);
        // factorization lever — opt-in, off (applied by the driver at construction).
        assert!(!u_back_column_scatter);
        // append Forrest-Tomlin-update scheme — a default-off race arm; the carry ships.
        assert!(!ft_scheme_append);
        // packed FT-update scheme — PROMOTED: ADR 0074 (the packed FT-update scheme is the shipped default).
        // Tempo 0.9340 / Sprint 0.8994, every leg, same optimum on every cell; `lp.simplex.factorization.update.scheme =
        // "carry"` is the pre-flip carry.
        assert!(ft_scheme_packed);
        // Commit B + consumption-aware guard — PROMOTED to the default as one
        // configuration (ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default), won the ship-gate two-binary ABBA). The old carry is
        // `--set lp.simplex.factorization.update.column_driven.enabled=false --set lp.simplex.factorization.update.column_driven.consumption_guard=false`.
        // ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry) — the sparse BFRT flip route is PROMOTED to the default. Old carry:
        // `lp.simplex.method.dual.ratio_test.flip_sparse = false`.
        // ADR 0032 (the DSE weight sweep rides the entering column's support instead of scanning `0..m`) — the sparse DSE weight sweep is PROMOTED to the default (bit-identical;
        // Sprint 0.9967 at 40 cycles, all four legs). Old carry: `lp.simplex.method.dual.pricing.steepest.sweep_sparse = false`.
        assert!(steepest_sweep_sparse);
        // ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75) — row-wise accumulate PRICE PROMOTED to the default (Cruise 0.9241, 22/22 same
        // optimum). Old carry: `lp.simplex.method.dual.price_accumulate = false`.
        assert!(price_accumulate);
        assert!(long_step_flip_sparse);
        assert!(column_driven_update);
        assert!(column_driven_consumption_guard);
        // ADR 0036 (the maintained column store is labelled by anchor, not by U-position) — the anchored column store is the default. Old carry: `lp.simplex.factorization.update.column_driven.anchor = false`.
        assert!(column_driven_anchor);
        // ADR 0038 (the shifted-row append rides the elimination's walk) — the shifted-row append rides elim's walk by default.
        // Old carry: `lp.simplex.factorization.shift_in_elimination = false`.
        assert!(shift_in_elimination);
        // ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried) — the slipstream size route is the shipped default, and the two members
        // it routes keep their own defaults `false`. That trio is ONE assertion in three parts, and
        // the two `false`s are the load-bearing half: they are what "routed OUT" restores, so a
        // routed-out solve is the pre-flip carry exactly while both stay off. Flipping either
        // member's default would silently turn the route's carry branch into a second lever.
        assert!(!slipstream_candidate_set); // index-driven CHUZR — engaged only by the route or an explicit pin
        // the merit-cutoff list is the leaving-row choice — promoted 2026-09-13 on a Tempo
        // cross-section of 0.9586 at identical pivot paths (ADR 0094 (the dual leaving-row choice reads a merit-cutoff list) carries the numbers).
        assert!(row_choice_cutoff_list);
        // the lean list is how the merit-cutoff list is kept — promoted 2026-09-14 on a Tempo
        // cross-section of 0.9924 at identical pivot paths (ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and its band in a reserve) carries the numbers).
        assert!(row_choice_lean_list);
        // ADR 0075 (the maintained-violation CHUZR sweep is the shipped default) — the full-scan
        // sweep reads the maintained gap array. Old carry: `lp.simplex.method.dual.row_choice.sweep = "gather"`.
        assert_eq!(row_choice_sweep, ChuzrSweep::Maintained);
        // member 2 — the sparse x_B fold — is PROMOTED and unrouted (Tempo 0.9722, p = 0.000).
        // It is deliberately NOT part of the trio above any more: nothing restores it, because
        // nothing routes it.
        assert!(slipstream_sparse_basic_update);
        // ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) — the synthetic phase-1 stall budget is the default. The same pin that
        // held it off through its ABBA now holds the promotion: `lp.simplex.method.dual.phase1.stall_budget = false` is the A
        // arm of any re-race, and it only reaches the pre-flip carry while this default is `true`.
        assert!(phase1_stall_budget);
        // seat resync — refused in August on the node leg alone, re-raced under ADR 0046 (the suite decides, not a leg or a cell; the verdict tier is the goal's) and
        // promoted (ADR 0048 (the phase-1 seat resync is the default): Cruise 0.9901 / 0.9934, Sprint 0.9080). `lp.simplex.method.dual.phase1.boundflip.seat_resync = false` is
        // the pre-flip carry.
        assert!(boundflip_seat_resync);
        // phase-1 strip recompute — off in the carry until it wins the ship-gate.
        assert!(!costshift_strip_recompute);
        // ADR 0049 — the post-handoff pace check is the default (Cruise 0.9199 vs null
        // [0.9986, 1.0014], Sprint 0.9493). `lp.simplex.method.dual.phase1.pace_check = false` is the pre-flip carry, the A
        // arm of any re-race.
        assert!(phase1_pace_check);
        // ADR 0050 (the pace check's window arms off the census peak) — the peak-armed window is the default (Cruise 0.9172 vs null
        // [0.9988, 1.0012], Sprint 0.9721). `lp.simplex.method.dual.phase1.pace_peak_arming = false` is the pre-flip carry.
        assert!(phase1_pace_peak_arming);
        // census route — off in the carry until it wins the ship-gate.
        assert_eq!(phase1_auto_shift_share, None);
        // The cost-shift path's dual-side strip is on (cost-shift-path-only; the bound-flip
        // carry never shifts phase-1 costs).
        // `lp.simplex.method.dual.phase1.costshift.strip = false` is the pre-arm.
        assert!(costshift_strip);
        // ADR 0076 (the primal pricing screens fixed nonbasics) — the movability screen is the
        // default (Tempo 0.9905 at 16 cycles, Sprint 0.9884). `lp.simplex.method.primal.fixed_screen = false` is the
        // pre-flip carry, the A arm of any re-race.
        assert!(primal_fixed_screen);
        // The slipstream size route is DISARMED in the carry. Measured on Tempo against the
        // routed carry, removing the route and both members reads 1.0015 vs null
        // [0.9925, 1.0076], p = 0.637 — it earns nothing, so it is not carried. `lp.simplex.method.dual.slipstream.mode = "by_size"`
        // re-arms it for an A/B arm; member 1 remains reachable by `lp.simplex.method.dual.slipstream.candidate_set`.
        assert!(!slipstream_by_size);
        // No callbacks: the shipped solve reports nothing.
        assert!(callbacks.is_empty());
        // ADR 0019 (the class-routed entering-column FTRAN is the default) — the class-routed entering-column FTRAN is armed (post-re-race,
        // Sprint ship-gate 0.9955/0.9945 twice, node leg 0.876).
        assert!(ftran_col_routing);
        // Sampled col-class observation is not carried — it is the raced re-allocation of the
        // time-strided observation budget.
        assert!(!density_sampling);
        // ADR 0020 (the alpha cross-check is the dual spine's drift signal) — the alpha cross-check drift signal is armed (Sprint ship-gate
        // B/A 0.9609, all ten cells < 1).
        assert!(drift_check);
        // Threshold-pivoting escalation on numerical trouble — off in the carry until it wins the
        // ship-gate.
        assert!(!pivot_threshold_escalation);
        // Test-only debug seams — production leaves them off.
        assert_eq!(dual_bland_iters, None);
        assert_eq!(bound_flip_abandon_floor, None);
        assert_eq!(drift_alpha_tol, None);
        // Production runs the shipped `PHASE1_STALL_CAP`; only a gate overrides it.
        assert_eq!(phase1_stall_cap_seam, None);
        assert_eq!(pace_check_consts, None); // test-only seam
        // Preprocessing — ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): the compiled default flipped `Auto@2000` → `On`, so the
        // pinned carry is presolve-ON (the presolver is `DefaultPresolve::shipped()`, asserted
        // field-by-field in `shipped_default_matches_measured_b_arm`).
        assert_eq!(presolve, PresolveMode::On);
        assert!(!dualize); // the dualizer is a default-off rung-1 variant
        assert_eq!(dualize_loop, DualizeLoop::Dual);
        // the primal loops run the Harris two-pass ratio test.
        assert_eq!(primal_ratio_test, PrimalRatioTest::Harris);
        assert!(scale); // residual-gated scaling armed in the carry (default-on, verified)
        // the primal start-construction crash is a default-off race component (carry sacrosanct).
        assert!(!start_crash);
        // increment 2: the node-shape selector is a default-off routing policy (carry sacrosanct).
        assert!(!method_by_shape);
        // the narrow-reopt DSE routing bar is off — warm re-solves keep the batched default
        // until the MILP per-lever gate earns the flip.
        assert_eq!(dse_reopt_per_row_below, None);
        // the instance-adaptive DSE-recompute route is UNSET (it takes
        // `DSE_BATCH_DEFAULT`) — a default-off race arm until resolves.
        assert_eq!(adaptive_dse_batch, None);
        // the instance-adaptive refactorize-clock route is UNSET too.
        assert_eq!(adaptive_refactor_clock, None);
        // so is the instance-adaptive dual-pricer route — and this one has a second reason
        // to stay unset, on top of `COMPOUND_DEFAULT` being `false`: its tree is still the
        // placeholder (`COMPOUND_FITTED == false`), so there is nothing fitted to arm.
        assert_eq!(adaptive_compound, None);
        // the instance-adaptive dualize route is UNSET too (`DUALIZE_DEFAULT` is `false`, and its
        // tree is the placeholder: `DUALIZE_FITTED == false`).
        assert_eq!(adaptive_dualize, None);
        // the instance-adaptive FT-chain route is UNSET too (`FT_CHAIN_DEFAULT` is `false`).
        assert_eq!(adaptive_ft_chain, None);
        // x_B resync-cadence sweep seams — `None` = the compiled consts (`XB_RESYNC_MARGIN` 10,
        // `XB_RESYNC_PERIOD` 64), so the shipped cadence stays compile-time and byte-identical
        // to the pre-seam carry.
        assert_eq!(resync_margin_pivots, None);
        assert_eq!(resync_period_pivots, None);
        // the long-chain guard fires on the DRIFT IT LAST REPLACED, not on position in the eta
        // window — promoted 2026-09-12 on a Tempo cross-section of 0.9017 with the forge-fitted
        // skip cap, six of seven legs WIN against their own nulls (ADR 0091 (the long-chain x_B guard fires on measured drift) carries the numbers).
        // The positional arm keeps an off switch, `lp.simplex.resync.margin.adaptive = false`: a promotion whose
        // predecessor cannot be re-run leaves a debt nobody can re-read.
        assert!(resync_margin_adaptive);
        // Both None: the carry reads the compiled constants, which is what makes an unflagged
        // solve the baseline arm of the forge sweep these overrides exist for.
        assert!(resync_quiet_share.is_none());
        assert!(resync_skip_cap.is_none());
        // The periodic trigger's drift-gated form is a race arm until its Tempo ship-gate reads it;
        // the carry's periodic refresh is unconditional (every `XB_RESYNC_PERIOD` pivots).
        assert!(!resync_period_adaptive);
        assert!(!rebuild_on_drift); // the drift-triggered rebuild is a default-off race arm
        assert!(rebuild_work_clock.is_none()); // the work clock's RHO is fitted on the forge first
        assert!(rebuild_amortized_clock); // ADR 0214 (a chain runs past the count budget while its updates cost less than a rebuild)
        // …and the pins that actually matter: the RESOLVED values the solve entry reads.
        assert!(!Options::default().adaptive_dse_batch_enabled());
        assert!(!Options::default().adaptive_refactor_clock_enabled());
        assert!(!Options::default().adaptive_compound_enabled());
        assert!(!Options::default().adaptive_ft_chain_enabled());

        // The enum's own `Default` must agree with the field default (both are the carry).
        assert_eq!(Phase1Strategy::default(), Phase1Strategy::Adaptive);
    }

    /// **Precedence — an explicit per-unit setting outranks the compiled default in *both*
    /// directions, and an unset unit takes that default.** Asserted on the resolvers the solve
    /// entry actually calls, so a future unit copying this shape inherits a tested contract rather
    /// than a convention. The unset arms track the default *constants* rather than a hardcoded
    /// `false`, so flipping one by ADR keeps the contract tested instead of breaking an
    /// expectation that was only incidentally true.
    #[test]
    fn explicit_unit_setting_outranks_the_compiled_default() {
        let resolve = |explicit: Option<bool>| {
            Options {
                adaptive_dse_batch: explicit,
                ..Options::default()
            }
            .adaptive_dse_batch_enabled()
        };
        assert_eq!(
            resolve(None),
            crate::lp::adaptive::instance::DSE_BATCH_DEFAULT
        );
        assert!(resolve(Some(true)), "explicit ON runs a parked unit");
        assert!(
            !resolve(Some(false)),
            "explicit OFF disarms a defaulted unit"
        );

        let resolve_clock = |explicit: Option<bool>| {
            Options {
                adaptive_refactor_clock: explicit,
                ..Options::default()
            }
            .adaptive_refactor_clock_enabled()
        };
        assert_eq!(
            resolve_clock(None),
            crate::lp::adaptive::instance::REFACTOR_CLOCK_DEFAULT
        );
        assert!(resolve_clock(Some(true)));
        assert!(!resolve_clock(Some(false)));
    }
}
