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
use crate::dual_phase1::{BoundFlipPhase1, CostShiftPhase1, DualPhase1};
use crate::dual_pricing::{DualDantzig, DualPricer, DualSteepestEdge};
use crate::dual_ratio_test::{DualBfrtRatio, DualRatioTest, DualTextbookRatio};
use crate::model::{Lp, Sense};
use crate::orchestrator::{Serial, SolveOrchestrator};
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

/// **#844 sustain — minimum row count to arm the trusted-recurrence schedule.** The burden sustain
/// removes is the exact recompute's `m` BTRANs per reset, so the prize scales with `m`: below a few
/// hundred rows the whole carry recompute schedule costs ~nothing (csched007, `m = 347`: 31
/// recomputes ≈ 10.8k tiny BTRANs) while the risk — path perturbation on a knife-edge degenerate
/// bound-flip phase 1 (measured: csched007-ON phase-1 2637 → 6685 iters under sustain, the same
/// lottery every DSE-adjacent lever loses there) — is size-independent. So a small-`m` solve arms
/// pure risk for no prize; below this bar sustain leaves the solve byte-identical to the carry.
/// Placed between the largest measured no-prize members (csched007 `m = 347` lottery-loss; neos17
/// `m = 486` a STABLE +6.3% ABBA regression on a ~3k-BTRAN prize; scfxm2 `m = 542` a wash) and the
/// smallest measured beneficiary (25fv47 `m = 738`, ABBA 0.823 ON) — margins 58 below / 138 above,
/// not a knife-edge fit. Static and per-instance provable (the certification's zero-fire guarantee
/// needs no runtime counterfactual). Re-examine on the longer tiers. `dse-sustain-844`.
const DSE_SUSTAIN_MIN_ROWS: usize = 600;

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

/// **#513 positive-edge — default band/preference factor `psi`** used when [`PositiveEdgeConfig::enabled`]
/// is armed but [`PositiveEdgeConfig::psi`] is `None` (CLP uses ~`0.5`). A compatible row is
/// preferred whenever its merit clears `psi · best_incompatible` — so smaller `psi` is more aggressive.
/// At `psi ≥ 1` the preference is off (pure DSE); the armed default is deliberately `< 1` so that
/// `dual_positive_edge: true` alone actually steers (the bit-identical-to-off config is `psi ≥ 1`).
const POSITIVE_EDGE_DEFAULT_PSI: f64 = 0.5;

/// **#721 bound-flip post-handoff early-abandon floor.** The minimum post-handoff iteration budget
/// the bound-flip true-bounds `dual_phase2` is given before it abandons to the cost-shifting phase-1
/// fallback (`dual_phase1_bound_flip` arms `bound_flip_handoff_cap = max(ntot, this)`). Set well above
/// the entire broad-9's healthy post-handoff convergence envelope (the slowest healthy case is
/// `80bau3b` at ~6.6k post-handoff iters, [[post-pe-iteration-gap]]) with a wide margin, so a
/// converging bound-flip run is NEVER abandoned on the carry; only the degenerate-grind pathology
/// (assignment / QAP roots that run far past it) trips it. Larger instances get the proportional
/// `ntot` term instead. Tuned once (#721) against the measured grind / healthy split, not per-run.
const HANDOFF_ABANDON_FLOOR: u64 = 20_000;

/// **#781 ADAPTIVE bound-flip abandon floor** — the tighter small-instance floor used by
/// [`Phase1Strategy::Adaptive`](options::Phase1Strategy::Adaptive) in place of [`HANDOFF_ABANDON_FLOOR`].
/// Set just above the broad-9's *measured* healthy post-handoff envelope (the slowest healthy case is
/// `greenbea` at 3322 post-handoff iters; the only case whose post-handoff count exceeds its own `ntot`
/// is `25fv47`, 2833 > 2392) — so every `Flats` bound-flip post-handoff loop still converges below the
/// `max(ntot, this)` window and is **never** abandoned (the #563 fingerprint is identical to the
/// `Conservative` carry), while the small-`ntot` degenerate roots (`csched007` `ntot` 2109, `qap10`
/// 5970) hand off to cost-shift far sooner than the carry's 20000. The ~1.5× margin over 3322 guards
/// the byte-identity against carry drift; the fingerprint gate is the hard backstop. Tuned once (#781)
/// against the measured Flats / degenerate split, not per-run.
const ADAPTIVE_ABANDON_FLOOR: u64 = 5_000;

/// Solve configuration: the pluggable-strategy selectors and the [`Options`] tunables struct.
/// Carved into [`options`] (issue #563) — pure config, no solve logic — and re-exported flat so
/// `simplex::Options` / `simplex::Driver` keep their original paths.
mod options;
pub use options::{
    DebugSeams, Driver, DseConfig, DualConfig, DualPhase1Mode, DualRatioConfig, EdgeWeightMode,
    Options, PRESOLVE_AUTO_ROWS_THRESHOLD, Phase1Strategy, PositiveEdgeConfig, PresolveMode,
};

/// The primal simplex driver — two-phase primal, pricing entry, primal ratio test — carved out of
/// the `Solver` loop (issue #563). Shares `phase2`/`price`/`reduced_cost`/feasibility helpers with
/// the dual driver (`pub(super)`). Byte-identical move.
mod primal;

/// The dual simplex driver — phase 1/2, CHUZR, perturbation, reduced-cost maintenance — carved out
/// of the `Solver` loop (issue #563). Byte-identical move.
mod dual;

/// The dual ratio test — smallest-ratio + #359 largeAlpha band + #140/#582 BFRT long step and its
/// boxed-flip helpers — carved out of the dual driver (issue #563). Byte-identical move.
mod dual_ratio;

/// Dual steepest-edge reference weights + #513 positive-edge compatibility pricing, carved out of
/// the `Solver` driver (issue #563). Additional `impl Solver` methods, byte-identical move.
mod dse;

/// The driver spine — the `run` dispatch plus the pivot/factorization plumbing both drivers share
/// (FTRAN/BTRAN, `apply_step`, refactorize triggers, basis-state maintenance, result packaging) —
/// carved out of the `Solver` loop (issue #563). The primal/dual drivers reach the shared plumbing
/// through `pub(super)`. Byte-identical move.
mod driver;

/// The LP<->B&B reoptimization entry (#925 surfaces 1+2, #142): dual warm-start a node relaxation
/// from a parent's basis statement + node bound overrides.
mod reopt;
pub use reopt::{WarmStart, reoptimize};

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

/// The named structural **approaches** registry (ADR 0007,
/// `wiki/decisions/0007-structural-approach-seam.md`). Each approach is a whole *composition* over
/// the factorization (Seam F) and orchestrator (Seam O) seams, selected **once per solve** — a
/// coarse decision where dynamic dispatch is fine (ADR 0002); the chosen composition is then
/// statically dispatched on the per-pivot hot path.
///
/// This is the **single place** a structural approach is wired: a new approach (HYDRA, CLEAVER, …)
/// adds one variant here and one arm in [`solve_with_approach`] — never a scatter of ad-hoc flags.
/// Until an approach **provably beats the carry** on the suites (lever-promotion protocol),
/// [`Approach::Carry`] is the only one wired and is the compiled default.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Approach {
    /// The shipped carry: the [`Serial`] orchestrator over the
    /// [`SparseLu`] factorization — the byte-identical, zero-overhead default every challenger must
    /// beat before it promotes.
    #[default]
    Carry,
}

/// Solve `lp` with a named structural [`Approach`] (the ADR 0007 registry dispatch). The
/// [`Approach::Carry`] arm is byte-identical to [`solve`]; structural approaches are added as new
/// arms here as they land (default-off until each is measured a win).
#[must_use]
pub fn solve_with_approach(lp: &Lp, opts: &Options, approach: Approach) -> Solution {
    match approach {
        Approach::Carry => solve(lp, opts),
    }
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
    let result = DefaultPresolve::shipped().presolve(lp);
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
            other_refactorizes: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            dse_batched_recomputes: 0,
            dse_refactor_sweeps: 0,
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
            bound_flip_phase1_fell_back: false,
            bound_flip_handoff_iters: 0,
            farkas_ray: None,
            phases: PhaseBreakdown::default(),
            // Presolve-proven infeasible — no solve ran (#196 HOOK 2).
            dse_weights: None,
            basic_vars: Vec::new(),
            var_status: Vec::new(),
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

/// **#819 Phase 2/3 — the runtime→type erase boundary for the dual composition.** Resolve the three
/// runtime dual selectors — [`EdgeWeightMode`] → [`DualPricer`], `opts.dual.ratio.bound_flip` →
/// [`DualRatioTest`], [`DualPhase1Mode`] → [`DualPhase1`] — into their compile-time types, then
/// construct and run the monomorphized [`Solver`]. This is the *single* ADR-0007 registry point where
/// the dual composition crosses from runtime values into compile-time-specialized code (the dual
/// analogue of how the primal pricer flows in via [`solve_with_pricing`]), so every caller keeps
/// passing `opts` and the hot loop stays branch-free. The `2×2×2` arms are the bounded, auditable set
/// of runtime-reachable dual compositions; each is byte-identical to the pre-#819
/// `Solver::new(..).run()` under the matching selectors.
fn run_dual_erased<'a, B: Basis, P: Pricing, R: RatioTest, O: SolveOrchestrator>(
    lp: &'a Lp,
    opts: &'a Options,
    basis: B,
    pricing: P,
    ratio: R,
    orchestrator: O,
) -> Solution {
    // One construct-and-run per composition; only the matched arm executes, so the single move of
    // `basis`/`pricing`/`ratio`/`orchestrator` into `Solver::new` is well-formed in every arm.
    macro_rules! run {
        ($dp:expr, $dr:expr, $h:expr) => {
            Solver::new(lp, opts, basis, pricing, ratio, orchestrator, $dp, $dr, $h).run()
        };
    }
    use DualPhase1Mode::{BoundFlip as PhBoundFlip, CostShift as PhCostShift};
    use EdgeWeightMode::{DualDantzig as EwDantzig, DualSteepestEdge as EwDse};
    match (
        opts.edge_weight,
        opts.dual.ratio.bound_flip,
        opts.dual_phase1,
    ) {
        (EwDse, true, PhBoundFlip) => run!(DualSteepestEdge, DualBfrtRatio, BoundFlipPhase1),
        (EwDse, true, PhCostShift) => run!(DualSteepestEdge, DualBfrtRatio, CostShiftPhase1),
        (EwDse, false, PhBoundFlip) => run!(DualSteepestEdge, DualTextbookRatio, BoundFlipPhase1),
        (EwDse, false, PhCostShift) => run!(DualSteepestEdge, DualTextbookRatio, CostShiftPhase1),
        (EwDantzig, true, PhBoundFlip) => run!(DualDantzig, DualBfrtRatio, BoundFlipPhase1),
        (EwDantzig, true, PhCostShift) => run!(DualDantzig, DualBfrtRatio, CostShiftPhase1),
        (EwDantzig, false, PhBoundFlip) => run!(DualDantzig, DualTextbookRatio, BoundFlipPhase1),
        (EwDantzig, false, PhCostShift) => run!(DualDantzig, DualTextbookRatio, CostShiftPhase1),
    }
}

/// Solve `lp` with an explicit [`Basis`] factorization (default [`Devex`] pricing and [`Standard`]
/// ratio test, **no scaling**). The factorization is rebuilt from the starting basis before the
/// first solve, so it may be passed in fresh. Used to cross-check basis implementations against the
/// same pricing.
#[must_use]
pub fn solve_with<B: Basis>(lp: &Lp, opts: &Options, basis: B) -> Solution {
    run_dual_erased(lp, opts, basis, Devex::new(), Standard, Serial)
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
        run_dual_erased(
            scaled,
            opts,
            SparseLu::new(basis_rows),
            Devex::new(),
            Standard,
            Serial,
        )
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
    run_dual_erased(lp, opts, basis, pricing, Standard, Serial)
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
    run_dual_erased(lp, opts, basis, pricing, ratio, Serial)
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

/// The core of [`farkas_ray_is_valid`] against **explicitly supplied** variable/row boxes instead of
/// `lp`'s own bounds. The matrix `A` still comes from `lp` — branching only tightens bounds, never
/// touches `A` — but the boxes are threaded in so a **warm-started node solve** (#925) can certify
/// infeasibility against its *node* bounds. On the warm path the tightened `(col, lo, hi)` overrides
/// live in the solver's working arrays (`self.lo`/`self.hi`), while `self.lp` is the immutable,
/// shared **root** model; validating the ray against the root's looser bounds would fail to certify a
/// node made infeasible purely by branching, wrongly stalling the dual into `IterationLimit`. For a
/// cold solve the caller passes `lp`'s own bounds (`self.lo[..n] == lp.col_lower`, etc. — see
/// `Solver::new`), so this is bit-identical to the pre-#925 behavior.
#[must_use]
pub(crate) fn farkas_ray_certifies(
    lp: &Lp,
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

    let (zx_min, zx_max) = interval(&z, col_lower, col_upper);
    let (ys_min, ys_max) = interval(y, row_lower, row_upper);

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
struct Solver<
    'a,
    B: Basis,
    P: Pricing,
    R: RatioTest,
    O: SolveOrchestrator,
    DP: DualPricer,
    DR: DualRatioTest,
    H: DualPhase1,
> {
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
    /// The pluggable **per-pivot solve orchestrator** (ADR 0007, Seam O): how the FTRAN/BTRAN
    /// solves are dispatched against [`Basis`]. The carry [`Serial`]
    /// is a zero-sized pass-through, so the default composition is byte-identical to a direct call.
    orchestrator: O,
    /// The pluggable **dual leaving-row (edge-weight) rule** ([`DualPricer`], #819 Phase 2): the dual
    /// counterpart to [`pricer`](Self::pricer). Today a zero-sized marker
    /// ([`DualSteepestEdge`] for the carry, [`DualDantzig`] for the oracle) that carries only the rule's
    /// *identity*: the DSE weight state (`dse_weight`/`dse_tau`/…) still lives on this struct, gated by
    /// the monomorphized [`DualPricer::USES_STEEPEST_EDGE`] const instead of the old runtime
    /// `edge_weight` enum. It becomes the *stateful* owner of those weights in a later phase, once the
    /// `SimplexCore<F, O>` view is carved (plan Part 2/6) — hence the field is stored (not
    /// `PhantomData`) even though this phase reads only the type-level const, never the value.
    // Phase 2 reads only `DP::USES_STEEPEST_EDGE` (a type-level const); the stored ZST becomes the
    // stateful pricer whose weights are read each pivot in Phase 2b/Phase 4.
    #[allow(dead_code)]
    dual_pricer: DP,
    /// The pluggable **dual leaving-step (CHUZC) rule** ([`DualRatioTest`], #819 Phase 3): the dual
    /// counterpart to [`ratio`](Self::ratio). A zero-sized marker ([`DualBfrtRatio`] for the carry,
    /// [`DualTextbookRatio`] for the exact-ratio oracle) carrying only the rule's *identity* — the
    /// BFRT/textbook methods stay on this struct, gated by the monomorphized
    /// [`DualRatioTest::USES_BOUND_FLIP`] const instead of the old `opts.dual.ratio.bound_flip` bool
    /// (Phase 3 reads only the const, never the value; the state relocates in Phase 4).
    #[allow(dead_code)]
    dual_ratio: DR,
    /// The pluggable **dual phase-1 rule** ([`DualPhase1`], #819 Phase 3): a zero-sized marker
    /// ([`BoundFlipPhase1`] for the carry, [`CostShiftPhase1`] for the #141 spine). A **cold** seam —
    /// the `run()` dispatch reads the monomorphized [`DualPhase1::USES_BOUND_FLIP`] const once per
    /// solve (plan §3.2: type-for-identity, cold-dispatch-for-execution), not a hot-loop parameter.
    #[allow(dead_code)]
    dual_phase1: H,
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
    /// catches every trigger at the one choke point. Partitions exactly by trigger: startup +
    /// residual + eta-budget + [`other`](Self::other_refactorizes) (#731). `singular_repairs` is an
    /// overlay on those triggers, not a partition member. Surfaced on [`Solution::refactorizes`].
    /// Diagnostics only.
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
    /// **Other (uncategorized-trigger) refactorizes (#731).** From-scratch rebuilds through the
    /// [`Self::refactorize_basis`] choke point under none of the named triggers — the dual-loop
    /// cycle-break, the no-entering / no-leaving drift-retry reinverts, the post-handoff
    /// primal-cleanup pre-factor, the primal no-progress retry, and the #721 bound-flip→cost-shift
    /// fallback reset. Bumped at each call site right where `refactorizes` increments (mirroring
    /// `eta_budget_refactorizes`), it is the fourth trigger that completes the choke-point trigger
    /// partition `refactorizes == 1 + residual + eta_budget + other`. (`singular_repairs` is an
    /// overlay on those triggers, not a partition member — see [`Self::refactorizes`].) Surfaced on
    /// [`Solution::other_refactorizes`]. Diagnostics only.
    other_refactorizes: u64,
    /// **#334** total DSE CHUZR **re-chooses** (the write-back-on-select rejections in
    /// [`dual_choose_leaving_validated`](Self::dual_choose_leaving_validated)): each is one extra
    /// leaving-row BTRAN. Perf's #338 found this is a per-pivot *storm* (≈83/iter on degen3 under DSE) —
    /// the real DSE per-pivot cost, separate from the degen3 *cycling* that #223 perturbation fixes.
    /// Surfaced so #334 can measure whether perturbation also tames the storm (rate ≤ 2/iter ⇒ DSE
    /// wall-positive) or only fixes the cycle (storm remains ⇒ DSE correct-but-not-winning). 0 off DSE.
    dse_rechooses: u64,
    /// **#22 DSE weight-rot guard** — how many exact whole-vector weight recomputes fired (each is `m`
    /// BTRANs). Driven by [`DseConfig::recompute_interval`] in the measurement probe; later by the
    /// divergence trigger. `0` unless the guard is armed. Diagnostics only — pairs with
    /// [`dse_rechooses`](Self::dse_rechooses) to show the storm-vs-refresh tradeoff.
    dse_recomputes: u64,
    /// **#922 batched-recompute firing counter** — of the [`dse_recomputes`](Self::dse_recomputes)
    /// above, how many were serviced by the blocked B⁻ᵀ row-norms kernel (`--dse-recompute-batched`)
    /// rather than the `m`-BTRAN per-row carry. Guard-only: `0` under the carry, `> 0` only when the
    /// batched path fired — the *discriminating* non-vacuity observable for the same-optimum gate and
    /// the Sprint ABBA (`dse_recomputes` counts the event for either kernel, so it can't tell them
    /// apart). Decision-point state, kept in release like the other recompute counters.
    dse_batched_recomputes: u64,
    /// **#22 smart trigger** — the iteration index of the last exact weight recompute, for the
    /// periodic-reset layer (`iters - last_dse_recompute_iter ≥ period`). Reset on every recompute and on
    /// a fresh factorization. `0` unless [`DseConfig::smart_refresh`] is armed.
    last_dse_recompute_iter: u64,
    /// **#22 smart trigger** — the worst weight-divergence ratio `max(updated/exact, exact/updated)`
    /// observed at CHUZR *this pivot* (computed free from the accept-threshold's `exact` vs `updated`).
    /// The dual loop fires a recompute when this exceeds [`DSE_DIVERGENCE_RATIO_MAX`]; reset to `1.0` at
    /// the start of each CHUZR. `1.0` (no divergence) unless [`DseConfig::smart_refresh`] is armed.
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
    /// **DSE m-BTRAN recompute wall attribution (feature `ftran-profile`).** Total nanoseconds spent in
    /// the exact whole-vector [`recompute_dse_weights`](Self::recompute_dse_weights) pass across the
    /// solve — summed over BOTH trigger sites (the smart/interval trigger in `dual_phase2` and the
    /// refactorize-tied recompute in `refactorize_basis`). This is the #860 count-storm's DIRECT wall
    /// size: samply self-time scatters the m near-empty BTRANs into `reach`/`sort`/scatter buckets and
    /// under-attributes them, so a per-call timer is the only honest sizing of "is the recompute the
    /// residual wall driver on this instance?". Printed to stderr at solve end.
    #[cfg(feature = "ftran-profile")]
    dse_recompute_nanos: u64,
    /// **Per-recompute nanos DISTRIBUTION (feature `ftran-profile`).** Each individual
    /// [`recompute_dse_weights`](Self::recompute_dse_weights) pass's wall, in call order — so a
    /// per-call histogram (p50/p90/p99/max) can test whether the recompute cost is a FAT TAIL (a few
    /// late recomputes, on rotted weights → denser ρ → costly `eᵢ` BTRANs, dominate) vs. uniform. The
    /// #11 sustain lever removes the periodic/refactorize recomputes but keeps the divergence net, so
    /// "which recomputes does it remove — the cheap ones or the tail?" decides the realized greenbea
    /// prize. Printed to stderr at solve end alongside the sum.
    #[cfg(feature = "ftran-profile")]
    dse_recompute_samples: Vec<u64>,
    /// **Entering-column FTRAN wall — greenbea LANE-2 sizing (feature `ftran-profile`, #15/#581).**
    /// Total nanoseconds spent in the per-pivot entering-column FTRAN `col = B⁻¹ a_q`
    /// ([`ftran_col`](Self::ftran_col), timed at the dual phase-2 spine call site). This is the genuine
    /// per-pivot solve the [[greenbea-on-wall-decomposition]] samply attributed ~13% of greenbea's ON
    /// wall to — direct-timed here so the per-op cost (÷ [`entering_ftran_calls`]) can be compared to
    /// HiGHS's `kSimplexNlaFtran` clock to size the LANE-2 ~2× per-op kernel gap. Printed at solve end.
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    entering_ftran_nanos: u64,
    /// Number of entering-column FTRANs — the divisor for the per-op entering-FTRAN cost above.
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    entering_ftran_calls: u64,
    /// **Factorize (from-scratch LU rebuild) wall — greenbea LANE-2 sizing (feature `ftran-profile`,
    /// #15/#581).** Total nanoseconds spent in the from-scratch LU factorization
    /// (`BasisFactorization::refactorize`, timed at the single choke point [`refactorize_basis`]). The
    /// [[greenbea-on-wall-decomposition]] samply attributed ~21% of greenbea's ON wall to this fresh,
    /// un-explored bucket (~23 rebuilds); direct-timing it here gives the per-rebuild cost (÷
    /// [`refactorizes`]) to compare to HiGHS's `INVERT` clock. Printed at solve end with the sum and the
    /// per-rebuild distribution ([`factorize_samples`]).
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    factorize_nanos: u64,
    /// Per-rebuild factorize nanos in call order (feature `ftran-profile`) — the distribution behind the
    /// sum, to expose a fat tail (a late expensive rebuild vs uniform per-rebuild cost).
    #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
    factorize_samples: Vec<u64>,
    /// **#140 BFRT** — total **bound flips** taken across the solve (boxed nonbasics moved to their
    /// opposite bound during the long-step ratio test). Surfaced on [`Solution::bound_flips`]; `0` when
    /// [`DualRatioConfig::bound_flip`] is off or on a 0 %-boxed instance (`degen3`/`25fv47`). With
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
    /// the **true** costs. Empty (never allocated) unless [`DualConfig::perturb`] is on and the basis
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
    /// [`PositiveEdgeConfig::enabled`] is armed**, so the base solve pays nothing. A stale partition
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
    /// **#844 sustain** — did the *most recent* basis-changing pivot's Forrest–Tomlin eta update get
    /// **rejected** (`SparseLu::update` returned `false` — a numerically unstable spike/pivot), forcing
    /// the from-scratch rebuild? Written unconditionally at the `apply_step` update site; read by the
    /// sustain sweep decision: a rejected update is a numerical red flag on exactly the quantities the
    /// rank-1 sweep would consume (`γ_new = w_p/α_p²` with an ugly pivot injects garbage weights), so
    /// sustain keeps the carry's sweep-skip for those pivots and sweeps only across *representational*
    /// (eta-budget) rebuilds. Untouched (stale) on bound-flip pivots, which never reach the sweep.
    ft_update_rejected: bool,
    /// **#844 sustain — the armed decision:** [`DseConfig::sustain`] AND `m ≥`
    /// [`DSE_SUSTAIN_MIN_ROWS`] (the size-scaled economics gate — see the constant). Resolved once at
    /// construction; every sustain read (layer-3 gate, τ re-form, sweep-skip, periodic floor) uses
    /// this, so a below-bar solve is byte-identical to the carry with the flag on.
    dse_sustain_active: bool,
    /// **#844 sustain — sweeps across rebuilds.** How many refactorized pivots ran the full rank-1
    /// sweep where the carry would have skipped it (sustain change *a*; change *b* is the recompute
    /// drop, observable on [`Solution::dse_recomputes`]). The cert's non-vacuity observable for the
    /// sweep half of the lever: `0` under the carry and below the m-bar, ≈ the DSE-phase rebuild
    /// count when sustain is armed. Surfaced on [`Solution::dse_refactor_sweeps`].
    dse_refactor_sweeps: u64,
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
    /// **#781 handoff observable.** The bound-flip **post-handoff** dual-loop iteration count — how many
    /// true-bounds dual pivots the loop ran before it either converged or tripped the early-abandon
    /// window. Equal to the abandon window ([`Phase1Strategy::abandon_window`]) when the loop *abandoned*
    /// (`bound_flip_phase1_fell_back == true`), or to the convergence count when it converged. Recorded
    /// once, just after the post-handoff loop, **before** any cost-shift retry overwrites
    /// `phases.primal2`. The [`Phase1Strategy`] non-vacuity observable: on a degenerate root it reads the
    /// abandon window, so an `Adaptive` solve (5000 / `ntot`) reads strictly below a `Conservative` solve
    /// (20000), proving the lever cut the wasted bound-flip pass. `0` when bound-flip never reached the
    /// post-handoff loop (synthetic-only conclusion, the primal driver, a warm dual root). Diagnostics /
    /// gate observable only — it never changes the solve.
    bound_flip_handoff_iters: u64,
    /// **#721 bound-flip post-handoff non-convergence budget.** When `Some(cap)`, the simplex loops
    /// treat `iters >= cap` as a resource limit *in addition to* the user's [`Options::max_iters`] —
    /// an **internal** early-abandon budget armed only around the bound-flip true-bounds `dual_phase2`
    /// (the post-handoff loop). On some severely primal-degenerate LPs (assignment / QAP roots —
    /// `qap10`, `sct2`, `neos-5107597-kakapo`) the bound-restore injects a large primal infeasibility
    /// that loop degenerate-grinds without converging, while the robust cost-shifting phase 1 (#141)
    /// solves the same LP in far fewer iterations. Tripping this budget abandons bound-flip *early*
    /// (before the user's cap / wall deadline is spent) so the [`run`](Self::run) dispatch can fall
    /// back to cost-shift with a fair budget. `None` everywhere else (the entire broad-9, where
    /// bound-flip converges far below the budget), so the carry path is unchanged.
    bound_flip_handoff_cap: Option<u64>,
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

impl<
    'a,
    B: Basis,
    P: Pricing,
    R: RatioTest,
    O: SolveOrchestrator,
    DP: DualPricer,
    DR: DualRatioTest,
    H: DualPhase1,
> Solver<'a, B, P, R, O, DP, DR, H>
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        lp: &'a Lp,
        opts: &'a Options,
        mut basis_fact: B,
        mut pricer: P,
        ratio: R,
        orchestrator: O,
        dual_pricer: DP,
        dual_ratio: DR,
        dual_phase1: H,
    ) -> Self {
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
        //
        // #819 Phase 2: the steepest-edge identity is now the type parameter `DP`, so the gate reads
        // the monomorphized `DP::USES_STEEPEST_EDGE` const rather than the runtime `edge_weight` enum
        // (the CLI/bindings selector erases to `DP` at the `Solver::new` construction boundary). Same
        // value in the same context, so the allocation decision — and thus every downstream
        // `!dse_weight.is_empty()` dispatch — is byte-identical to the enum path it replaces.
        let dse_enabled = opts.driver == Driver::Dual && DP::USES_STEEPEST_EDGE;
        // #513 positive-edge is a dual leaving-row filter; meaningful only under the dual driver.
        // Allocating the `w` buffer only when armed keeps the base solve byte-for-byte unchanged.
        let positive_edge_enabled = opts.driver == Driver::Dual && opts.dual.positive_edge.enabled;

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
            dse_sustain_active: opts.dual.dse.sustain && m >= DSE_SUSTAIN_MIN_ROWS,
            basis: (n..ntot).collect(), // start with the all-logical basis
            x: vec![0.0; ntot],
            basis_fact,
            pricer,
            ratio,
            orchestrator,
            dual_pricer,
            dual_ratio,
            dual_phase1,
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
            other_refactorizes: 0,
            dse_rechooses: 0,
            dse_recomputes: 0,
            dse_batched_recomputes: 0,
            dse_refactor_sweeps: 0,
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
            #[cfg(feature = "ftran-profile")]
            dse_recompute_nanos: 0,
            #[cfg(feature = "ftran-profile")]
            dse_recompute_samples: Vec::new(),
            #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
            entering_ftran_nanos: 0,
            #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
            entering_ftran_calls: 0,
            #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
            factorize_nanos: 0,
            #[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]
            factorize_samples: Vec::new(),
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
            singular_basis: false,
            bound_flip_phase1_fell_back: false,
            bound_flip_handoff_iters: 0,
            bound_flip_handoff_cap: None,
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
    /// or the [`Options::time_limit`] wall-clock deadline (#342), or the internal #721 bound-flip
    /// post-handoff budget ([`bound_flip_handoff_cap`](Self::bound_flip_handoff_cap)) when armed.
    /// All exit with [`Status::IterationLimit`] — "cap hit, no answer", never a false status. The
    /// clock is read only when a deadline is armed (`None` short-circuits), and only once per simplex
    /// iteration (the loop tops), so the unlimited path pays one branch. The internal budget is `None`
    /// on every non-fallback path (the entire broad-9), so it costs one extra branch there.
    fn hit_resource_limit(&self) -> bool {
        self.iters >= self.opts.max_iters
            || self.bound_flip_handoff_cap.is_some_and(|c| self.iters >= c)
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
            col_type: Vec::new(),
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["c0".into(), "c1".into()],
        }
    }

    /// Build an armed (dual + positive-edge) `Solver` with a factorized all-logical basis, and pin the
    /// structural reduced costs into the dual-degenerate band so `D` is non-empty (the refresh aggregates
    /// them). Returns a solver on which `positive_edge_refresh()` does real work.
    fn armed_solver_at_refreshable_state(
        lp: &Lp,
    ) -> Solver<
        '_,
        SparseLu,
        Devex,
        Standard,
        Serial,
        DualSteepestEdge,
        DualBfrtRatio,
        BoundFlipPhase1,
    > {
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
            SparseLu::new(lp.num_rows()),
            Devex::new(),
            Standard,
            Serial,
            DualSteepestEdge,
            DualBfrtRatio,
            BoundFlipPhase1,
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
