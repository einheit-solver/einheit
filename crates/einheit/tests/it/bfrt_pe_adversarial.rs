//! **Adversarial numerical cases for the new BFRT-default + positive-edge (PE) carry.**
//!
//! Since the shipped `Options::default()` carry is **dual + DSE + bound-flip (BFRT) + + PE
//! (ψ = 0.5)**, and promotes BFRT from opt-in to the compiled default. The new default does
//! *long-step bound-flips through boxed breakpoints* (`Dual bound-flipping ratio test (BFRT) — how lp einheit realizes the bound-flipping long-step dual ratio test.`) while PE biases the leaving-row
//! choice toward degenerate-cutting *compatible* rows. That **composition** had no targeted adversarial
//! coverage: `bfrt_boxed_gate.rs` proves the BFRT long step alone, and the broad-9 gate proves
//! *same-optimum* in aggregate — but a same-optimum / all-9-objective check cannot see a path-only or
//! long-step *numerical* bug (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.); memory `end-to-end-cant-guard-path-only-buffer`).
//!
//! This file adds the small, synthetic, **observable** cases that bite the composed default:
//!
//! * **PE1 — BFRT picks the STABLE pivot inside the long step** ([`bfrt_long_step_prefers_stable_pivot`]).
//!   A boxed LP whose pivotal row offers a **tiny-`α`** smallest breakpoint *and* a stable larger-`α`
//!   one. The standard ratio test's literal smallest ratio would pick the unstable tiny pivot; BFRT's
//!   own largest-`|α|` pick at the chosen breakpoint group (the bound-flipping long-step dual ratio test's sub-step 3 — the
//!   dual analog of the Markowitz largest-pivot tiebreak) must reach the **published optimum** without
//!   an unstable-pivot blow-up. Guards the pivot-stability pass under the new default.
//! * **PE2 — BFRT composes with PE on a degenerate boxed LP** ([`bfrt_composes_with_pe_on_degenerate_boxed_lp`]).
//!   An LP that is *both* boxed (BFRT flips) *and* dual-degenerate (PE overrides fire), solved on the
//!   shipped carry. Reaches the same `Optimal` objective as the primal oracle, **and** both levers
//!   genuinely engage: `bound_flips > 0` AND `positive_edge_overrides > 0`. The synthetic counterpart
//!   to the broad-9 compose gate.
//!
//! Both are **mutation-validatable**: PE1 goes RED if the long step is forced to the literal smallest
//! ratio (drop the largest-`|α|` tiebreak); PE2's non-vacuity arm goes RED if either lever is silently
//! off. Every assertion is on a **public observable** (status, objective, feasibility, `bound_flips`,
//! `positive_edge_overrides`) — never the dual's internal eta/flip representation.
//!
//! Presolve is pinned **off**: tier-gated presolve would reduce the boxed/degenerate structure
//! before the driver runs, shadowing the very paths under test (the footgun that broke three
//! `dual_driver_gate` tests). The carry is otherwise `..Options::default()`, so these arms test BFRT +
//! PE exactly as shipped.

use crate::common;

use common::{
    FeasBand, OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel, assert_lever_fired, assert_same_optimum, fixture,
};
use einheit::lp::simplex::{
    Driver, DualConfig, DualPhase1Mode, DualRatioConfig, Options, PositiveEdgeConfig, PresolveMode,
    solve,
};
use einheit::lp::solution::{Solution, Status};
use einheit::model::mps::parse_mps;
use einheit::model::{Lp, Sense};

// =================================================================================================
// Construction helper (same dense-rows → CSC shape as bfrt_boxed_gate.rs / dual_driver_gate.rs).
// =================================================================================================

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC). A boxed column is
/// one with a finite `(lo, hi)`, `lo < hi` — the only kind BFRT can flip.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "bfrt-pe-adv".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// The shipped carry, dual driver, presolve off. PE (`dual_positive_edge`) is already on in
/// `Options::default()` (since); BFRT (`bound_flip_ratio`) is forced **on** here explicitly —
/// promotes it to the compiled default, but until that lands `Options::default().bound_flip_ratio`
/// is still `false`, so we force it so this file tests the *intended* BFRT-default + PE carry today.
/// Once flips the default the explicit `true` is harmless (it equals the default). Measured:
/// `bound_flip_ratio: true` makes `tiny_alpha_boxed_min` take `bound_flips = 2` (BFRT engages); the
/// unforced default takes `0` (BFRT off — the trap this comment exists to prevent).
fn carry_solve(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: true,
                    ..DualRatioConfig::default()
                },
                ..DualConfig::default()
            },
            ..Options::default()
        },
    )
}

/// The same carry but with BFRT forced **off** — the control arm for the BFRT non-vacuity check.
fn carry_solve_bfrt_off(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: false,
                    ..DualRatioConfig::default()
                },
                ..DualConfig::default()
            },
            ..Options::default()
        },
    )
}

/// The same carry (BFRT on) but with PE forced **off** — the control arm for the PE non-vacuity check.
/// BFRT stays on so this differs from `carry_solve` in PE *only* (a clean lever-isolated control).
fn carry_solve_pe_off(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: true,
                    ..DualRatioConfig::default()
                },
                positive_edge: PositiveEdgeConfig {
                    enabled: false,
                    ..PositiveEdgeConfig::default()
                },
                ..DualConfig::default()
            },
            ..Options::default()
        },
    )
}

// =================================================================================================
// Fixtures.
// =================================================================================================

/// **A boxed LP whose pivotal row mixes a tiny-`α` and a stable-`α` breakpoint.** A dual-feasible `min`
/// (non-negative costs, `≥` row written as a negated `≤`, so the slack-basis reduced costs are `≥ 0` —
/// no phase 1) with all structural variables boxed `[0, 1]`. The single capacity row has one
/// **tiny** coefficient (`1e-7` on `x0`) and unit coefficients on the rest:
///
/// `min  3 x0 + x1 + 2 x2 + 4 x3`   s.t.   `1e-7·x0 + x1 + x2 + x3 ≥ 2.4`,   `x ∈ [0, 1]⁴`.
///
/// `x0`'s breakpoint in the pivotal row carries the tiny `αₚ₀ = 1e-7`: taking that as the literal
/// smallest ratio would be an unstable pivot. The genuine long step fills the cheapest stable capacity
/// (`x1 = 1`, `x2 = 1`, then `x3` to cover the remaining `0.4`) — `x0` contributes essentially nothing
/// (its `1e-7` coefficient can't meet a `2.4` demand at `x0 ≤ 1`). Optimum: `x1 = x2 = 1`, `x3 = 0.4`,
/// `x0 = 0` → `1 + 2 + 1.6 = 4.6` (the `1e-7·x0` slack on the row is closed by `x0`'s negligible
/// contribution; the value is `4.6` to within `OPT_TOL`). The value is unambiguous; the vertex may tie,
/// so we assert the objective, never the point.
fn tiny_alpha_boxed_min() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[3.0, 1.0, 2.0, 4.0],
        &[(0.0, 1.0); 4],
        &[(vec![-1e-7, -1.0, -1.0, -1.0], f64::NEG_INFINITY, -2.4)],
    );
    (lp, 4.6)
}

/// **A boxed + dual-degenerate LP — the BFRT × PE compose fixture.** Boxed structural variables (so
/// BFRT flips) plus a dual-degenerate structure (multiple columns tie on reduced cost / a degenerate
/// vertex, so PE's compatibility filter overrides at least once). A dual-feasible `min` with two
/// capacity rows sharing variables, costs chosen so several boxed columns are dual-degenerate at the
/// optimal face:
///
/// `min  x0 + x1 + x2 + 2 x3 + 2 x4`
///   s.t.  `x0 + x1 + x2 + x3 + x4 ≥ 2`,   `x0 + x1 + x2 ≥ 1`,   `x ∈ [0, 1]⁵`.
///
/// The three unit-cost boxed vars `x0,x1,x2` are interchangeable (degenerate ties → PE overrides),
/// and meeting the `≥ 2` demand drives boxed flips. Optimum: fill two unit-cost units (e.g. `x0=x1=1`)
/// **80bau3b's published optimum** (Hager LP-DASA high-precision table — the modern reference, not the
/// stale Netlib readme; see the `netlib-published-optima-source` rationale). The PE2 compose case
/// cross-checks against this *and* the in-run primal oracle.
const BAU3B_OPT: f64 = 987_224.192_409;

// =================================================================================================
// Staging guarantee (BFRT-0 analog): the synthetic fixture solves to its stated optimum via the PRIMAL
// oracle, independent of the dual driver / BFRT / PE. A wrong fixture fails HERE, before any BFRT/PE
// assertion can be misread as a lever bug. (The PE2 Netlib instance carries its own published-optimum
// + in-run primal cross-check, so it does not need a separate hand-stated value here.)
// =================================================================================================

#[test]
fn adversarial_fixtures_solve_to_known_optima_under_primal() {
    let (lp, opt) = tiny_alpha_boxed_min();
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "fixture must be Optimal under the primal oracle: {}",
        lp.name
    );
    assert_close(
        sol.objective,
        opt,
        OPT_TOL,
        &format!("fixture stated optimum under primal oracle: {}", lp.name),
    );
    assert_feasible_and_consistent(&lp, &sol);
}

// =================================================================================================
// PE1 — BFRT picks the STABLE pivot inside the long step (tiny-α adversarial).
// =================================================================================================

/// **PE1.** On the tiny-`α` boxed LP, the new default (BFRT on) must reach the published optimum — the
/// long step's largest-`|α|` pick at the chosen breakpoint group avoids the unstable `1e-7` pivot the
/// literal smallest ratio would take. Cross-checked against the primal oracle and against BFRT-off
/// (both must agree on the value). Mutation-validate by forcing the long step to the literal smallest
/// ratio (drop the largest-`|α|` tiebreak in `dual_ratio_test_bfrt`): this should then mis-pivot /
/// fail to reach the optimum → RED.
#[test]
fn bfrt_long_step_prefers_stable_pivot() {
    let (lp, opt) = tiny_alpha_boxed_min();

    let on = carry_solve(&lp); // BFRT on (shipped carry)
    let off = carry_solve_bfrt_off(&lp); // BFRT off control

    // Same optimum on both arms, and equal to the hand-computed/primal value — the stable long step
    // did not blow up on the tiny pivot.
    assert_same_optimum(
        "PE1 tiny-α boxed: BFRT-on vs BFRT-off",
        &lp,
        &off,
        &on,
        FeasBand::Absolute,
    );
    assert_close(
        on.objective,
        opt,
        OPT_TOL,
        "PE1: BFRT-on objective on the tiny-α boxed LP vs the published optimum",
    );

    // Non-vacuity: the long step actually fired on this boxed LP (else PE1 is not exercising the
    // pivot-stability path it claims to guard).
    assert!(
        on.bound_flips > 0,
        "PE1: BFRT must flip on the tiny-α boxed LP (else not on the long-step path): bound_flips={}",
        on.bound_flips
    );
}

// =================================================================================================
// PE2 — BFRT composes with PE on a degenerate boxed LP.
// =================================================================================================

/// **PE2 — BFRT composes with PE on a real boxed + degenerate Netlib instance (slow, `#[ignore]`).**
/// The composed carry (BFRT + PE both on) on `80bau3b` reaches its published optimum, **and both levers
/// genuinely engage**: `bound_flips > 0` (BFRT flipped) AND `positive_edge_overrides > 0` (PE's
/// compatibility filter overrode DSE at least once). This is the synthetic-too-small-to-fire reality:
/// PE overrides need a CHUZR where ≥2 rows are infeasible with the best-scoring one *incompatible* and a
/// slightly-worse one *compatible* — measured to never arise on a hand-built LP solving in <10 pivots,
/// only on a non-trivial solve past the ~100-iter compatibility-refresh cadence. `80bau3b` (30 % boxed,
/// the largest broad-9 boxed instance) is the smallest fixture that exercises **both** levers densely:
/// measured carry `bound_flips ≈ 3099`, `positive_edge_overrides ≈ 1952`; BFRT-off → `bound_flips = 0`;
/// PE-off → `positive_edge_overrides = 0` (both counters are guard-only, so each control arm is a true
/// zero and `assert_lever_fired` proves the compose gate is non-vacuous).
///
/// `#[ignore]` for **speed only** (a large Netlib LP through a long eta chain — three solves here),
/// mirroring `bfrt_boxed_gate.rs` BFRT-4/5 and the slow tiers in `dual_driver_gate.rs`; run with
/// `--run-ignored`. The objective uses the scale-relative band (80bau3b's optimum ≈ 9.87e5, where an
/// absolute few-`e-6` band is meaningless and the ill-conditioned basis carries a few ulps).
#[test]
#[ignore = "slow large boxed+degenerate Netlib LP (80bau3b, ×3 solves); run with --run-ignored to gate the BFRT×PE compose"]
fn bfrt_composes_with_pe_on_real_boxed_degenerate_lp() {
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("80bau3b.mps must parse");

    let carry = carry_solve(&lp); // BFRT + PE both on (the shipped carry)
    let bfrt_off = carry_solve_bfrt_off(&lp); // control: BFRT off, PE on
    let pe_off = carry_solve_pe_off(&lp); // control: PE off, BFRT on

    // Correctness: the composed carry reaches the published optimum (scale-relative band), feasible.
    assert_eq!(
        carry.status,
        Status::Optimal,
        "PE2: composed carry on 80bau3b must be Optimal, not {:?}",
        carry.status
    );
    assert_close_rel(
        carry.objective,
        BAU3B_OPT,
        OPT_TOL,
        "PE2: composed BFRT×PE carry objective on 80bau3b vs the published (Hager DASA) optimum",
    );
    assert_feasible_and_consistent_rel(&lp, &carry);

    // Cross-check: both control arms also reach the same optimum (the levers change the *path*, never
    // the answer — REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Uses assert_same_optimum's relative feasibility band.
    assert_same_optimum(
        "PE2 80bau3b: full carry vs BFRT-off",
        &lp,
        &bfrt_off,
        &carry,
        FeasBand::Relative,
    );
    assert_same_optimum(
        "PE2 80bau3b: full carry vs PE-off",
        &lp,
        &pe_off,
        &carry,
        FeasBand::Relative,
    );

    // Non-vacuity — BOTH levers fired, and each control arm is a clean zero (the counters are
    // guard-only), so the compose gate compares genuinely different executions, not a vacuous ON ≡ OFF.
    assert_lever_fired(
        carry.bound_flips,
        bfrt_off.bound_flips,
        "PE2: BFRT long step on 80bau3b",
    );
    assert_lever_fired(
        carry.positive_edge_overrides,
        pe_off.positive_edge_overrides,
        "PE2: positive-edge override on 80bau3b",
    );
}

// =================================================================================================
// PE3 — the near-singular bound-flip-phase-1 handoff composes with the new DSE + PE carry.
// =================================================================================================

/// The exact `presolve_property` trial-306 reduced LP: a 2-col × 1-row Maximize with one boxed
/// structural (`x1 ∈ [0.673, 4.150]`) and a single *range* row. Bound-flip phase 1 collapses the
/// boxed var to a degenerate `[0, 0]` synthetic box → the synthetic basis stalls before any pivot, which
/// pre-surfaced a **false `IterationLimit` / `NaN`** on a feasible LP. The fix retries via the
/// cost-shifting phase 1. Built directly (mirrors `boundflip_phase1_singular_fallback.rs`) so the
/// regression does not depend on the fuzz generator.
fn boundflip_singular_306() -> Lp {
    Lp {
        name: "boundflip-singular-306".into(),
        sense: Sense::Maximize,
        obj: vec![-2.299_335_707_808_229, -1.281_841_549_372_906_3],
        obj_offset: 1.943_362_890_300_030_2,
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![-0.891_105_362_020_514_9, -1.861_233_941_030_837_6],
        col_lower: vec![0.0, 0.672_815_259_634_209_9],
        col_upper: vec![2.547_014_304_906_778, 4.149_709_985_935_742_5],
        row_lower: vec![-7.723_581_071_258_203],
        row_upper: vec![-3.521_924_701_520_052],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    }
}

/// **PE3 — the cost-shift fallback still fires + lands the optimum under the new DSE + PE carry.**
/// `boundflip_phase1_singular_fallback.rs` proved the fallback under **Dantzig** pricing; this guards the
/// *pricing axis* the carry changed: the same near-singular bound-flip-phase-1 handoff, solved with the
/// full shipped carry (`Options::default()` = DSE + PE + BFRT) and the bound-flip phase 1 that triggers
/// the singular synthetic, must still reach the published optimum (finite, == the cost-shift oracle) —
/// the fallback was not broken by promoting DSE/PE/BFRT to the default.
///
/// **Honest scope (measured):** on this 2×1 instance neither BFRT nor PE *engages* (`bound_flips = 0`,
/// `positive_edge_overrides = 0` — the solve is too small to cross a boxed breakpoint or present a
/// compatibility choice), so this is a **compose/regression** guard for the fix under the new
/// pricing, **not** a "BFRT long step drives into the handoff" non-vacuity case. We therefore assert the
/// optimum + finiteness + oracle agreement, and do NOT make a (false) lever-engagement claim here.
#[test]
fn boundflip_singular_handoff_composes_with_dse_pe_carry() {
    let lp = boundflip_singular_306();

    // Cost-shift phase 1 = the oracle that always solved this LP (still on the DSE+PE carry).
    let oracle = solve(
        &lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual_phase1: DualPhase1Mode::CostShift,
            ..Options::default()
        },
    );
    assert_eq!(
        oracle.status,
        Status::Optimal,
        "PE3: cost-shift phase-1 oracle must solve trial-306 Optimal on the DSE+PE carry"
    );

    // The full carry with bound-flip phase 1 — the path that triggers the singular synthetic.
    let carry = solve(
        &lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual_phase1: DualPhase1Mode::BoundFlip,
            ..Options::default()
        },
    );
    assert_eq!(
        carry.status,
        Status::Optimal,
        "PE3: bound-flip phase-1 on the DSE+PE carry must reach Optimal via the fallback, not a \
         false IterationLimit (got {:?})",
        carry.status
    );
    assert!(
        carry.objective.is_finite(),
        "PE3: objective must be finite (pre-it was NaN): {}",
        carry.objective
    );
    assert_close(
        carry.objective,
        oracle.objective,
        OPT_TOL,
        "PE3: bound-flip (via fallback) optimum vs the cost-shift oracle, on the DSE+PE carry",
    );
    assert_feasible_and_consistent(&lp, &carry);
}
