//! Root-LP convergence regression (#721) — the first einheit-vs-field *robustness*
//! gap surfaced by the node-LP tier ([[node-lp-benchmark]], #695).
//!
//! Three MIPLIB-2017 root **LP relaxations** drop out of the node-LP frozen subset
//! because einheit hits the iteration cap (`Status::IterationLimit`) on them while
//! HiGHS, GLOP, *and* CBC all solve them to optimality (cross-checked below):
//!
//! | instance              | LP-relaxation optimum            | HiGHS / GLOP / CBC |
//! | --------------------- | -------------------------------- | ------------------ |
//! | `neos-5107597-kakapo` | `0.0`                            | all Optimal        |
//! | `qap10`               | `332.566_227_653_671`            | all Optimal        |
//! | `sct2`                | `-231.116_963_819_466_6`         | all Optimal        |
//!
//! (Field optima agree to ~1e-12 relative across all three solvers, presolve-off;
//! captured 2026-06-24 with the suite's own verbatim adapters — `benchmarks/
//! cross_solver_suite.py` `_highs_run` / `_ortools_run`. CBC reports `iters=0`, the
//! known Clp-via-pywraplp reporting quirk, not a no-op solve.)
//!
//! **This is a RED-on-`main` regression test.** Today einheit returns
//! `IterationLimit` on each of the three (the failure issue #721 fixes); the
//! `<inst>_root_lp_reaches_known_optimum` tests below therefore FAIL on the current
//! carry. Once the math fix (#721, task #5) lands, einheit reaches each instance's
//! published LP optimum and they flip GREEN. To prove the RED is the *expected* failure
//! and not a parse/load error or a wrong answer, `root_lps_currently_hit_iteration_cap`
//! documents the present terminal status; it is annotated to be removed (or inverted)
//! together with the fix so the suite never silently keeps asserting the bug.
//!
//! Correctness, never a specific run (REQ-CORRECT-01/05): we assert only the reported
//! *objective* is the instance's true LP optimum (a property of the instance, not the
//! run) and that the returned point is feasible + objective-consistent — never a
//! vertex, an iteration count, or output ordering.
//!
//! These are large solves (qap10's root LP takes HiGHS ~32k iterations), so each test
//! is `#[ignore]`'d like the hard-tier `solve_known_optima` Netlib guards and runs
//! under the nightly `cargo nextest --run-ignored all` job (#521/#522). Invoke locally
//! with `--run-ignored all` (or `--ignored`), e.g.
//! `cargo nextest run -p einheit-lp --run-ignored all root_lp_convergence_721`.

mod common;

use common::{
    OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel, fixture,
};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;

/// The node-LP gate's solvability budget (`benchmarks/cross_solver_suite.py`
/// `MAX_ITERS`): the very cap that produced the #721 drops. A finite cap (not the
/// 1M `Options::default()` value) keeps the RED solve bounded, and it is generous
/// enough — the field solves all three in ≤ ~32k iterations — that a genuine
/// convergence fix is what flips the test GREEN, not extra iteration headroom.
const GATE_MAX_ITERS: u64 = 200_000;

/// The gate's per-solve wall cap (`benchmarks/cross_solver_suite.py` `TIME_LIMIT_S`).
/// Carried in the **bug-witness** so the RED solve **fails fast** instead of grinding:
/// measured 2026-06-24 on the carry, kakapo and qap10 are stuck in **primal phase-1**
/// at ~250 iters/s, so the `max_iters` cap alone would take ~13 min each to hit; the
/// gate's 120 s wall caps it (both surface `Status::IterationLimit` — the #342
/// "resource cap, no answer" contract returns `IterationLimit` for the time cap too,
/// never a false Optimal). sct2 instead reaches the 200k iteration cap in ~93 s.
/// Whichever cap bites first, the terminal status is the same `IterationLimit`.
const GATE_TIME_LIMIT_S: f64 = 120.0;

/// A **generous** wall cap for the GREEN correctness tests. Larger than the gate's 120 s
/// (`GATE_TIME_LIMIT_S`) so a correct-but-not-blazing #721 fix still passes — the GREEN
/// tests gate on *correctness* (Optimal at the known optimum), not on matching the
/// field's wall; a wall regression is a separate concern (the node-LP standing, #695),
/// not a reason to keep this regression RED. The field solves all three in ≤ ~32k iters,
/// so a genuine convergence fix lands far inside this bound.
const GREEN_TIME_LIMIT_S: f64 = 600.0;

/// Solve a node-LP root fixture under the **shipped carry**, presolve pinned **off**
/// (the node-LP engine measures the presolve-off relaxation; design §3 / `--presolve
/// off` in the gate), under the given iteration + wall caps. Every other knob is the
/// compiled default (`Options::default()` — dual + DSE + BFRT + positive-edge), i.e.
/// exactly the arm the gate ran when it dropped these three.
fn solve_root_lp_carry(
    fixture_name: &str,
    max_iters: u64,
    time_limit_s: f64,
) -> (einheit_lp::model::Lp, einheit_lp::solution::Solution) {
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
// GREEN goal — RED on `main`, flips GREEN with the #721 fix.
// =================================================================================================
//
// Each asserts the carry reaches the cross-checked LP-relaxation optimum and lands a feasible,
// objective-consistent point. On the current carry einheit returns `IterationLimit`, so the
// `status == Optimal` assertion FAILS — this is the regression the fix turns green.

/// `neos-5107597-kakapo` — LP-relaxation optimum `0.0` (field-cross-checked). Optimum is exactly
/// zero → absolute band. RED today (einheit `IterationLimit`); GREEN after #721.
#[test]
#[ignore = "slow large root LP (#721); run with --run-ignored all (nightly job #521/#522)"]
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
         einheit returns {:?} today — the #721 convergence gap",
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
/// root LP (HiGHS needs ~32k iterations). RED today (einheit `IterationLimit`); GREEN after #721.
#[test]
#[ignore = "slow large root LP (#721); run with --run-ignored all (nightly job #521/#522)"]
fn qap10_root_lp_reaches_known_optimum() {
    let (lp, sol) =
        solve_root_lp_carry("node-lp-root-qap10.mps", GATE_MAX_ITERS, GREEN_TIME_LIMIT_S);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "qap10 root LP must solve Optimal (HiGHS/GLOP/CBC all do); \
         einheit returns {:?} today — the #721 convergence gap",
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
/// (einheit `IterationLimit`); GREEN after #721.
#[test]
#[ignore = "slow large root LP (#721); run with --run-ignored all (nightly job #521/#522)"]
fn sct2_root_lp_reaches_known_optimum() {
    let (lp, sol) =
        solve_root_lp_carry("node-lp-root-sct2.mps", GATE_MAX_ITERS, GREEN_TIME_LIMIT_S);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "sct2 root LP must solve Optimal (HiGHS/GLOP/CBC all do); \
         einheit returns {:?} today — the #721 convergence gap",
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
// Current-failure witness — GREEN on `main` today, REMOVE/INVERT with the #721 fix.
// =================================================================================================
//
// These pin the *present* terminal status so the RED above is provably the #721 iteration-cap
// failure — not a parse error, a panic, or a silently-wrong Optimal at the wrong objective. They
// pass on the current carry and MUST be deleted (or flipped to `assert_ne!`) in the same change
// that lands the fix, so the suite never keeps asserting the bug as if it were intended (the
// "regression test for every bug, removed when the bug is fixed" discipline). The math owner of
// task #5 and I coordinate the swap: when `*_reaches_known_optimum` goes green, these go away.
//
// A no-conclusion cap-hit is the only acceptable current status — never a *false* Optimal at a
// wrong objective (that would be a soundness bug, REQ-CORRECT-01, far worse than slow). We assert
// the status is exactly `IterationLimit` for all three.

#[test]
#[ignore = "slow large root LP (#721); run with --run-ignored all. REMOVE with the #721 fix."]
fn root_lps_currently_hit_iteration_cap() {
    for fixture_name in [
        "node-lp-root-neos-5107597-kakapo.mps",
        "node-lp-root-qap10.mps",
        "node-lp-root-sct2.mps",
    ] {
        let (_lp, sol) = solve_root_lp_carry(fixture_name, GATE_MAX_ITERS, GATE_TIME_LIMIT_S);
        assert_eq!(
            sol.status,
            Status::IterationLimit,
            "{fixture_name}: documents the #721 failure as a no-conclusion cap-hit (never a false \
             Optimal at a wrong objective). If this now reports Optimal the #721 fix has landed — \
             delete this witness and rely on the `*_reaches_known_optimum` GREEN tests.",
        );
    }
}
