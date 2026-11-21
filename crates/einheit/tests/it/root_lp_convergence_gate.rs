//! Root-LP convergence regression — the first einheit-vs-field *robustness* gap surfaced by the
//! node-LP benchmark tier, which measures the LPs a MIP solver solves at its branch-and-bound nodes
//! rather than only the root relaxation.
//!
//! Three MIPLIB-2017 root **LP relaxations** used to drop out of the node-LP frozen
//! subset because einheit hit the iteration cap (`Status::IterationLimit`) on them
//! while HiGHS, GLOP, *and* CBC all solved them to optimality (cross-checked below).
//! The fix (the BoundFlip→CostShift post-handoff early-abandon fallback,
//! `dual_phase1_bound_flip`) makes einheit reach each instance's optimum too; this
//! module is the **permanent regression** guarding against re-introduction:
//!
//! | instance              | LP-relaxation optimum            | HiGHS / GLOP / CBC |
//! | --------------------- | -------------------------------- | ------------------ |
//! | `neos-5107597-kakapo` | `0.0`                            | all Optimal        |
//! | `qap10`               | `332.566_227_653_671`            | all Optimal        |
//! | `sct2`                | `-231.116_963_819_466_6`         | all Optimal        |
//!
//! (Field optima agree to ~1e-12 relative across all three solvers, presolve-off;
//! captured 2026-06-24 with the benchmark harness's own verbatim cross-solver-suite
//! adapters (`_highs_run` / `_ortools_run`). CBC reports `iters=0`, the
//! known Clp-via-pywraplp reporting quirk, not a no-op solve.)
//!
//! **History.** This started as a RED-on-`main` regression: before the fix einheit returned
//! `IterationLimit` on all three, so the `<inst>_root_lp_reaches_known_optimum` tests
//! FAILED on the carry, and a companion `root_lps_currently_hit_iteration_cap` witness
//! pinned the present terminal status (so the RED was provably the convergence gap, not a
//! parse error or a false Optimal at a wrong objective). With the fix landed the
//! three tests are GREEN and the witness was **deleted** in the same change (it asserted
//! the now-fixed bug); the three GREEN tests are the permanent regression that re-fails if
//! the BoundFlip-handoff degenerate-grind ever returns.
//!
//! Correctness, never a specific run (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned
//! solution is feasible and its objective equals the proven optimum within tolerances.) and
//! REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode —
//! timing, search path, and which optimal solution is returned may vary run to run, but the
//! reported optimal objective value is always the true optimum.)): we assert only the reported
//! *objective* is the instance's true LP optimum (a property of the instance, not the run) and that
//! the returned point is feasible + objective-consistent — never a vertex, an iteration count, or
//! output ordering.
//!
//! These are large solves (qap10's root LP takes HiGHS ~32k iterations), so each test
//! is `#[ignore]`'d like the hard-tier `solve_known_optima` Netlib guards and runs
//! under the nightly `cargo nextest --run-ignored all` job. Invoke locally
//! with `--run-ignored all` (or `--ignored`), e.g.
//! `cargo nextest run -p einheit --run-ignored all root_lp_convergence_gate`.

use crate::common;

use common::{
    OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel, fixture,
};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

/// The node-LP gate's solvability budget (the benchmark harness's cross-solver-suite
/// `MAX_ITERS`): the very cap that produced the drops. A finite cap (not the
/// 1M `Options::default()` value) keeps the RED solve bounded, and it is generous
/// enough — the field solves all three in ≤ ~32k iterations — that a genuine
/// convergence fix is what flips the test GREEN, not extra iteration headroom.
const GATE_MAX_ITERS: u64 = 200_000;

/// A **generous** wall cap for the GREEN correctness tests. Larger than the gate's 120 s
/// so a correct-but-not-blazing fix still passes — the GREEN
/// tests gate on *correctness* (Optimal at the known optimum), not on matching the
/// field's wall; a wall regression is a separate concern (the node-LP standing),
/// not a reason to keep this regression RED. The field solves all three in ≤ ~32k iters,
/// so a genuine convergence fix lands far inside this bound.
const GREEN_TIME_LIMIT_S: f64 = 600.0;

/// Solve a node-LP root fixture under the **shipped carry**, presolve pinned **off**
/// (the node-LP engine measures the presolve-off relaxation; design §3 / `lp.simplex.presolve.mode =
/// "off"` in the gate), under the given iteration + wall caps. Every other knob is the
/// compiled default (`Options::default()` — dual + DSE + BFRT + positive-edge), i.e.
/// exactly the arm the gate ran when it dropped these three.
fn solve_root_lp_carry(
    fixture_name: &str,
    max_iters: u64,
    time_limit_s: f64,
) -> (einheit::model::Model, einheit::lp::solution::Solution) {
    let lp = parse_mps(&fixture(fixture_name))
        .unwrap_or_else(|e| panic!("{fixture_name} must parse as a pure LP: {e:?}"));
    let opts = Options {
        presolve: PresolveMode::Off,
        max_iters,
        time_limit: Some(time_limit_s),
        ..Options::default()
    };
    let sol = solve(&lp, &opts);
    (lp, sol)
}

// =================================================================================================
// GREEN goal — RED on `main`, flips GREEN with the fix.
// =================================================================================================
//
// Each asserts the carry reaches the cross-checked LP-relaxation optimum and lands a feasible,
// objective-consistent point. On the current carry einheit returns `IterationLimit`, so the
// `status == Optimal` assertion FAILS — this is the regression the fix turns green.

/// `neos-5107597-kakapo` — LP-relaxation optimum `0.0` (field-cross-checked). Optimum is exactly
/// zero → absolute band. RED today (einheit `IterationLimit`); GREEN after the fix.
#[test]
#[ignore = "slow large root LP; run with --run-ignored all (nightly job)"]
fn kakapo_root_lp_reaches_known_optimum() {
    let (lp, sol) = solve_root_lp_carry(
        "node-lp-root-neos-5107597-kakapo.mps",
        GATE_MAX_ITERS,
        GREEN_TIME_LIMIT_S,
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "neos-5107597-kakapo root LP must solve Optimal (HiGHS/GLOP/CBC all do); \
         einheit returns {:?} today — the convergence gap",
        sol.status,
    );
    assert_close(
        sol.objective,
        0.0,
        OPT_TOL,
        "neos-5107597-kakapo root-LP optimum",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// `qap10` — LP-relaxation optimum `332.566_227_653_671` (field-cross-checked). A genuinely hard
/// root LP (HiGHS needs ~32k iterations). RED today (einheit `IterationLimit`); GREEN after the
/// fix.
#[test]
#[ignore = "slow large root LP; run with --run-ignored all (nightly job)"]
fn qap10_root_lp_reaches_known_optimum() {
    let (lp, sol) =
        solve_root_lp_carry("node-lp-root-qap10.mps", GATE_MAX_ITERS, GREEN_TIME_LIMIT_S);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "qap10 root LP must solve Optimal (HiGHS/GLOP/CBC all do); \
         einheit returns {:?} today — the convergence gap",
        sol.status,
    );
    assert_close_rel(
        sol.objective,
        332.566_227_653_671,
        OPT_TOL,
        "qap10 root-LP optimum",
    );
    assert_feasible_and_consistent_rel(&lp, &sol);
}

/// `sct2` — LP-relaxation optimum `-231.116_963_819_466_6` (field-cross-checked). RED today
/// (einheit `IterationLimit`); GREEN after the fix.
#[test]
#[ignore = "slow large root LP; run with --run-ignored all (nightly job)"]
fn sct2_root_lp_reaches_known_optimum() {
    let (lp, sol) =
        solve_root_lp_carry("node-lp-root-sct2.mps", GATE_MAX_ITERS, GREEN_TIME_LIMIT_S);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "sct2 root LP must solve Optimal (HiGHS/GLOP/CBC all do); \
         einheit returns {:?} today — the convergence gap",
        sol.status,
    );
    assert_close_rel(
        sol.objective,
        -231.116_963_819_466_6,
        OPT_TOL,
        "sct2 root-LP optimum",
    );
    assert_feasible_and_consistent_rel(&lp, &sol);
}

// =================================================================================================
// Current-failure witness — REMOVED with the fix (was: GREEN on `main`, asserting the bug).
// =================================================================================================
//
// The `root_lps_currently_hit_iteration_cap` witness (asserting all three returned
// `Status::IterationLimit` on the un-fixed carry) was deleted in the same change that landed the
// fix, following the "remove the bug-witness when the bug is fixed"
// discipline — the three `*_reaches_known_optimum` GREEN tests above now cover these instances, and
// keeping a witness that asserts the (now-fixed) iteration-cap behaviour would re-fail or assert a
// bug the solver no longer has. The fix (the bound-flip→cost-shift early-abandon fallback,
// `dual_phase1_bound_flip`) makes the carry reach each instance's published LP optimum; that the
// status is no longer `IterationLimit` is exactly what those GREEN tests assert.

// Cap constants retained above (`GATE_MAX_ITERS`) are still used by the GREEN tests; the
// witness-only `GATE_TIME_LIMIT_S` was removed with the witness.
