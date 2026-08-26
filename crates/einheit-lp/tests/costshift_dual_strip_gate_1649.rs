//! **The #1649 dual-side strip gate** — the cost-shift phase 1's fall-back path converges where
//! the pre-#1649 one-shot strip grinds to the iteration cap.
//!
//! The incident: under `--dual-phase1 costshift` mcsched's Cruise node LP (`s0_d10`, presolve ON)
//! ran 300 000 pivots to the cap and reported an objective the harness read as MISMATCH — while
//! the *dual* loop converged fine (~3k pivots). The non-convergence is the **primal phase-2
//! cleanup after the strip**: mcsched shifts only ONE phase-1 column (the #1659 census), but
//! stripping the #223 perturbation over its 1263 zero-objective columns hands a massively
//! dual-infeasible, degenerate basis to a Devex primal cleanup with no anti-degeneracy story. The
//! cost-shift path is the fall-back the shipped bound-flip phase 1 retries through (#721), so a
//! cell that cannot converge on it has no safety net.
//!
//! **The gate pins the SHIPPED composition — presolve → #682 geometric-mean scaling → the dual
//! carry — not the unscaled library `solve()`.** The grind is a property of the *scaled* solve
//! (what the CLI binary and every harness run execute): on the unscaled model the same one-shot
//! strip converges mcsched in ~15k pivots, which mid-diagnosis masqueraded as the incident having
//! self-resolved under #1704/#1677. It had not — the unscaled path is simply a different
//! configuration. An arm run through plain `solve()` would be green with or without the strip and
//! prove nothing.
//!
//! The fix (`Options::costshift_dual_strip`, default on): remove the shift AND the perturbation
//! on the dual's own terms — bounded strip → repair (flip boxed wrong signs to their other bound,
//! re-shift one-sided/free by `−d̄`) → re-solve rounds, so the primal cleanup inherits at most a
//! small residual. `--no-costshift-dual-strip` is the pre-#1649 one-shot strip, kept as the A arm.
//!
//! Arms (the `lever-gate` two-arm shape plus the mechanism witness):
//!
//! * **Same-optimum + non-vacuity on the incident cell** — cost-shift + strip reaches the carry
//!   oracle's optimum on the mcsched node LP (measured: 4 874 iters, strip rounds 6, vs the
//!   carry's 1 255), with `dual_strip_rounds > 0` (fired) and the carry reading 0 (guard-only
//!   counter; also the default-pin — the bound-flip carry never strips). The objective bar is
//!   **relative**: the optimum's magnitude (~2e5) makes the absolute `OPT_TOL` band demand
//!   ~12-digit agreement between independently pivoted solves — the documented false-FAIL
//!   over-tightness, not a real wrong-answer hole.
//! * **Mechanism witness** — the pre-#1649 path (`costshift_dual_strip: false`) grinds to the cap
//!   on the same cell (measured: 26 978 primal-cleanup pivots at the 30k cap; 296 978 at 300k).
//!   This proves the fixture exercises the mechanism (the same-optimum arm cannot be vacuously
//!   green) and IS the red-without-the-fix run, permanently reachable through the off-switch.
//! * **Fast PR-CI arm** — a hand-built LP forcing the strip's boxed-flip repair (the strip's `y`
//!   move exposes a boxed column wrong-signed), so the strip provably engages (rounds ≥ 1, a
//!   flip) at the true optimum. Runs in PR CI; the mcsched arms are `#[ignore]`'d slow solves
//!   for the nightly `--run-ignored all` job (#521/#522).
//!
//! Correctness, never a specific run (REQ-CORRECT-01/05): status, objectives, feasibility, and
//! guard-only counters — never iteration counts, a vertex, or pivot paths.

mod common;

use common::{OPT_TOL, assert_close_rel, assert_feasible_and_consistent_rel, fixture};
use einheit_lp::basis::SparseLu;
use einheit_lp::builder::LpBuilder;
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::pricing::Devex;
use einheit_lp::scaling::GeometricMean;
use einheit_lp::simplex::{
    DualPhase1Mode, Options, PresolveMode, solve, solve_scaled, solve_with_presolve,
    solve_with_pricing,
};
use einheit_lp::solution::{Solution, Status};

/// The incident cell: mcsched's Cruise node LP (a benchmark-cache node LP, mcsched s0_d10),
/// HiGHS's as a fixture. Presolve ON — the configuration the #1649 cell failed under.
fn mcsched_node_lp() -> Lp {
    parse_mps(&fixture("node-lp-mcsched-s0-d10.mps"))
        .expect("mcsched s0_d10 node LP must parse as a pure LP")
}

/// The witness cap. The pre-#1649 path runs 300k pivots without converging (the suite's cap), so
/// a 30k budget — measured to still cap (26 978 primal pivots and climbing) — bounds the RED
/// arm's runtime while leaving the strip path (4 874 iters) generous headroom.
const GATE_MAX_ITERS: u64 = 30_000;

/// Solve through the **shipped composition**: presolve → the #682 gated geometric-mean scaling →
/// the dual carry (Devex primal pricing for the cleanup) — what the CLI binary executes
/// (`crates/einheit/src/cli/lp.rs`). The incident lives on the *scaled* solve; the unscaled
/// library [`solve`] converges the same cell either way and would make every mcsched arm vacuous.
fn solve_shipped(lp: &Lp, opts: &Options) -> Solution {
    solve_with_presolve(lp, true, |model| {
        solve_scaled(model, &GeometricMean::default(), |m| {
            solve_with_pricing(m, opts, SparseLu::new(m.num_rows()), Devex::new())
        })
    })
}

fn solve_costshift(lp: &Lp, strip: bool) -> Solution {
    let opts = Options {
        dual_phase1: DualPhase1Mode::CostShift,
        costshift_dual_strip: strip,
        presolve: PresolveMode::On,
        max_iters: GATE_MAX_ITERS,
        time_limit: Some(300.0),
        ..Options::default()
    };
    solve_shipped(lp, &opts)
}

/// The oracle: the shipped carry (bound-flip phase 1, every other knob the compiled default).
fn solve_carry(lp: &Lp) -> Solution {
    let opts = Options {
        max_iters: GATE_MAX_ITERS,
        time_limit: Some(300.0),
        ..Options::default()
    };
    solve_shipped(lp, &opts)
}

/// Same-optimum + non-vacuity on the incident cell. RED before #1649 (the cost-shift arm hit the
/// iteration cap instead of Optimal); GREEN with the dual-side strip.
#[test]
#[ignore = "slow node-LP solves (#1649); run with --run-ignored all (nightly job #521/#522)"]
fn costshift_dual_strip_reaches_mcsched_node_optimum() {
    let lp = mcsched_node_lp();
    let oracle = solve_carry(&lp);
    let challenger = solve_costshift(&lp, true);

    assert_eq!(
        oracle.status,
        Status::Optimal,
        "the carry oracle must solve the mcsched node LP Optimal (it takes ~1255 pivots)",
    );
    assert_eq!(
        challenger.status,
        Status::Optimal,
        "cost-shift + dual-side strip must reach Optimal on mcsched, not {:?} — \
         the #1649 fall-back convergence gap",
        challenger.status,
    );
    assert_close_rel(
        challenger.objective,
        oracle.objective,
        OPT_TOL,
        "mcsched node LP: cost-shift + strip objective vs the carry oracle",
    );
    assert_feasible_and_consistent_rel(&lp, &oracle);
    assert_feasible_and_consistent_rel(&lp, &challenger);

    // Non-vacuity + default-pin, both ends of the same question: the strip genuinely fired on the
    // challenger and repaired at least one exposed wrong sign, and the carry — whose phase 1 never
    // shifts costs — read zero on the guard-only counters.
    assert!(
        challenger.dual_strip_rounds > 0,
        "the dual-side strip never fired on mcsched (rounds = 0) — the same-optimum assert above \
         is vacuous; the cost-shift path did not take the strip"
    );
    assert!(
        challenger.dual_strip_flips + challenger.dual_strip_reshifts > 0,
        "mcsched's strip rounds must have repaired at least one exposed wrong sign (the \
         perturbation strip over its 1263 zero-objective columns is the #1649 mechanism); \
         zero repairs means the fixture no longer exercises it"
    );
    assert_eq!(
        oracle.dual_strip_rounds, 0,
        "the bound-flip carry must never take the dual-side strip (its phase 1 shifts no costs) — \
         nonzero means the default composition moved and this gate no longer pins the carry"
    );
}

/// The mechanism witness — the pre-#1649 one-shot strip (`--no-costshift-dual-strip`) hands the
/// whole stripped basis to the primal cleanup, which grinds mcsched past the cap on the shipped
/// (scaled) composition. This IS the red-without-the-fix run, permanently reachable through the
/// off-switch, and it proves the same-optimum arm above cannot pass vacuously: the fixture
/// demonstrably exercises the mechanism. (On the UNSCALED library `solve()` this same
/// configuration converges — do not "fix" this arm by switching it to `solve()`; that measures a
/// composition the harness never runs.)
#[test]
#[ignore = "slow node-LP solve to the iteration cap (#1649); run with --run-ignored all"]
fn one_shot_strip_grinds_mcsched_to_the_cap() {
    let lp = mcsched_node_lp();
    let sol = solve_costshift(&lp, false);
    assert_eq!(
        sol.status,
        Status::IterationLimit,
        "the pre-#1649 one-shot strip is expected to grind mcsched's primal cleanup past the \
         {GATE_MAX_ITERS}-pivot cap on the shipped scaled composition; {:?} means the mechanism \
         moved — re-examine whether the dual-side strip is still load-bearing",
        sol.status,
    );
    assert_eq!(
        sol.dual_strip_rounds, 0,
        "--no-costshift-dual-strip must keep the strip rounds off (the A arm is the pre-#1649 \
         path) — nonzero means the off-switch no longer reaches it"
    );
}

/// Fast PR-CI arm — the strip's boxed-flip repair, on a hand-built LP where every step is forced:
///
/// `min −x₁ + x₂ + x₃  s.t.  x₁ + x₂ − 2x₃ = 5`, `x₁ ∈ [0, ∞)`, `x₂ ∈ [0, 10]`, `x₃ ∈ [0, 3]`.
///
/// Cold, only the one-sided `x₁` is wrong-signed (`d̄ = −1`, no upper bound) — the cost-shift
/// phase 1 must *shift* it. On the shifted problem `x₁` enters at breakpoint 0 (the strictly
/// smallest ratio — `x₂` prices at 1, `x₃`'s pivotal sign is wrong for the rising row) and the
/// shifted optimum seats `x₁` basic at 5. The strip then moves `y` from 0 to −1, which flips
/// `d̄₃ = 1 − (−1)(−2) = −1` wrong-signed — a **boxed** column, so the repair is a bound flip to
/// `x₃ = 3` and one dual re-solve, landing the true optimum `x₁ = 11, x₂ = 0, x₃ = 3`, objective
/// **−8**. Proves the strip engages (rounds ≥ 1, a flip), and the answer is untouched — cheap
/// enough for PR CI (the mcsched arms above carry the full mechanism nightly).
#[test]
fn strip_flips_boxed_column_the_strip_exposes() {
    let mut b = LpBuilder::new().named("costshift-strip-flip");
    let x1 = b.add_var("x1", -1.0, 0.0, f64::INFINITY);
    let x2 = b.add_var("x2", 1.0, 0.0, 10.0);
    let x3 = b.add_var("x3", 1.0, 0.0, 3.0);
    b.add_constraint("r0", &[(x1, 1.0), (x2, 1.0), (x3, -2.0)], 5.0, 5.0);
    let lp = b.build().expect("the strip-flip LP builds");

    let opts = Options {
        dual_phase1: DualPhase1Mode::CostShift,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&lp, &opts);
    assert_eq!(sol.status, Status::Optimal);
    assert_close_rel(
        sol.objective,
        -8.0,
        OPT_TOL,
        "min −x1 + x2 + x3 on x1 + x2 − 2x3 = 5 (x3 flips to its upper bound)",
    );
    assert!(
        sol.dual_strip_rounds > 0,
        "stripping the one-sided x1's shift must expose x3 wrong-signed and take a strip round \
         (rounds = 0 reads as the strip never engaging — the arm would be vacuous)"
    );
    assert!(
        sol.dual_strip_flips > 0,
        "x3 is boxed, so the strip's repair must be a bound flip (flips = 0 means the repair \
         routed wrong)"
    );
}
