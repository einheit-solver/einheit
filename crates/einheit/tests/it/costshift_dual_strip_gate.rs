//! **The dual-side strip gate** — the cost-shift phase 1's fall-back path converges where
//! the pre-one-shot strip grinds to the iteration cap.
//!
//! The incident: under `lp.simplex.method.dual.phase1.use = "costshift"` mcsched's Cruise node LP (`s0_d10`, presolve ON)
//! ran 300 000 pivots to the cap and reported an objective the harness read as MISMATCH — while
//! the *dual* loop converged fine (~3k pivots). The non-convergence is the **primal phase-2
//! cleanup after the strip**: mcsched shifts only ONE phase-1 column (the census), but
//! stripping the perturbation over its 1263 zero-objective columns hands a massively
//! dual-infeasible, degenerate basis to a Devex primal cleanup with no anti-degeneracy story. The
//! cost-shift path is the fall-back the shipped bound-flip phase 1 retries through, so a
//! cell that cannot converge on it has no safety net.
//!
//! **The gate pins the SHIPPED composition — presolve → geometric-mean scaling → the dual
//! carry — not the unscaled library `solve()`.** The grind is a property of the *scaled* solve
//! (what the CLI binary and every harness run execute): on the unscaled model the same one-shot
//! strip converges mcsched in ~15k pivots, which mid-diagnosis masqueraded as the incident having
//! self-resolved under/. It had not — the unscaled path is simply a different
//! configuration. An arm run through plain `solve()` would be green with or without the strip and
//! prove nothing.
//!
//! The fix (`Options::costshift_dual_strip`, default on): remove the shift AND the perturbation
//! on the dual's own terms — bounded strip → repair (flip boxed wrong signs to their other bound,
//! re-shift one-sided/free by `−d̄`) → re-solve rounds, so the primal cleanup inherits at most a
//! small residual. `lp.simplex.method.dual.phase1.cost_shift_strip = false` is the pre-one-shot strip, kept as the A arm.
//!
//! Arms (same optimum with and without the lever, a non-vacuity check, and the mechanism witness):
//!
//! * **Same-optimum + non-vacuity on the incident cell** — cost-shift + strip reaches the carry
//!   oracle's optimum on the mcsched node LP (measured: 4 874 iters, strip rounds 6, vs the
//!   carry's 1 255), with `dual_strip_rounds > 0` (fired) and the carry reading 0 (guard-only
//!   counter; also the default-pin — the bound-flip carry never strips). The objective bar is
//!   **relative**: the optimum's magnitude (~2e5) makes the absolute `OPT_TOL` band demand
//!   ~12-digit agreement between independently pivoted solves — the documented false-FAIL
//!   over-tightness, not a real wrong-answer hole.
//! * **Mechanism witness** — the pre-path (`costshift_dual_strip: false`) grinds to the cap
//!   on the same cell (measured: 26 978 primal-cleanup pivots at the 30k cap; 296 978 at 300k).
//!   This proves the fixture exercises the mechanism (the same-optimum arm cannot be vacuously
//!   green) and IS the red-without-the-fix run, permanently reachable through the off-switch.
//! * **Fast PR-CI arm** — a hand-built LP forcing the strip's boxed-flip repair (the strip's `y`
//!   move exposes a boxed column wrong-signed), so the strip provably engages (rounds ≥ 1, a
//!   flip) at the true optimum. Runs in PR CI; the mcsched arms are `#[ignore]`'d slow solves
//!   for the nightly `--run-ignored all` job.
//!
//! **The mcsched arms pin the pre-ADR-0082 presolve (re-derived 2026-09-18).** ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's)
//! changed the shipped presolve's fill discipline and implied bounds, and
//! mcsched's reduced model moved by two rows and two columns (1588×1263 → 1586×1261). On the new
//! model the cost-shift dual loop converges with no primal cleanup at all (2533 pivots, strip rounds
//! 0), so strip ON and OFF solve it identically and neither mcsched arm exercises anything. With the
//! pre-flip presolve (`lp.simplex.presolve.fill_cap = 5`, `lp.simplex.presolve.row_fill = 20`,
//! `lp.simplex.presolve.implied_lone_infinite = "off"`, every other rule the shipped one) the mechanism is intact
//! and unchanged: the strip converges in 4767 pivots over 6 rounds (257 flips, 430 re-shifts) and
//! the pre-strip path grinds 26 894 primal-cleanup pivots into the 30k cap. The pin keeps the incident
//! model; scaling and the dual carry stay the shipped ones.
//!
//! **Is the strip still load-bearing? (the witness arm's question, answered 2026-09-18).** As a
//! mechanism, yes: on the incident model above it is still the difference between Optimal and the
//! cap. On the shipped composition, no measured cell needs it. Swept over the committed fixtures and
//! the test-instance cache (24 instances, presolve → scaling → dual, the cost-shift phase 1 and the
//! shipped bound-flip one, strip ON and OFF, 30k cap), the strip fires on 9 of them (greenbea,
//! 80bau3b, 25fv47, sct2, scfxm2, pilot87 and sierra on the cost-shift path; qap10 and pilot87
//! through the bound-flip fall-back) and the pre-strip path converges on every one, at the same
//! optimum. The strip is a safety net with no live witness on the shipped composition — kept,
//! because the cost-shift path is the fall-back, and a fall-back that caps out on the one model
//! known to need it is the hole the strip closed.
//!
//! **Both mcsched arms are recorded known failures since the dual-simplex levers of 2026-11-05
//! (ADR 0213 (a substitution pivot clears the stability bar at 0.01 of its row's or its column's largest entry),
//! ADR 0214 (a chain runs past the count budget while its updates cost less than a rebuild),
//! ADR 0215 (the forward solve stops below an exact zero)).** Under the shipped
//! presolve mcsched's reduced model moved again and the strip fires in no round; with the
//! presolve's pivot bar reverted the strip fires again, but the pre-strip path converges (Optimal inside the 30k
//! cap), so the mechanism witness is gone either way, and `amortized_clock: false` does not bring
//! it back. The gate needs an incident model on which the pre-strip path grinds on today's solver;
//! until it has one, the fast arm below is the only arm that exercises the strip, and the two
//! mcsched arms stay out of the nightly run.
//!
//! Correctness, never a specific run (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned
//! solution is feasible and its objective equals the proven optimum within tolerances.) and
//! REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode —
//! timing, search path, and which optimal solution is returned may vary run to run, but the
//! reported optimal objective value is always the true optimum.)): status, objectives, feasibility,
//! and guard-only counters — never iteration counts, a vertex, or pivot paths.

use crate::common;

use common::{OPT_TOL, assert_close_rel, assert_feasible_and_consistent_rel, fixture};
use einheit::lp::basis::SparseLu;
use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::pricing::Devex;
use einheit::lp::scaling::GeometricMean;
use einheit::lp::simplex::{
    DualPhase1Mode, Options, PresolveMode, solve, solve_scaled, solve_with_pricing,
};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Lp;
use einheit::model::LpBuilder;
use einheit::model::mps::parse_mps;

/// The incident cell: mcsched's Cruise node LP (a benchmark-cache node LP, mcsched s0_d10),
/// HiGHS's as a fixture. Presolve ON — the configuration the cell failed under.
fn mcsched_node_lp() -> Lp {
    parse_mps(&fixture("node-lp-mcsched-s0-d10.mps"))
        .expect("mcsched s0_d10 node LP must parse as a pure LP")
}

/// The witness cap. The pre-path runs 300k pivots without converging (the suite's cap), so
/// a 30k budget — measured to still cap (26 978 primal pivots and climbing) — bounds the RED
/// arm's runtime while leaving the strip path (4 874 iters) generous headroom.
const GATE_MAX_ITERS: u64 = 30_000;

/// The presolve the incident was measured under: the shipped config with the aggregator's fill
/// discipline and implied bounds as they were before ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's).
/// Under the shipped presolve mcsched's reduced model no longer exercises the strip — see the
/// module doc.
fn incident_presolve() -> DefaultPresolve {
    DefaultPresolve::shipped()
        .aggregator_fill(5, 20)
        .implied_lone_infinite(false)
}

/// Solve through the **shipped composition** over the incident's presolve: presolve → the gated
/// geometric-mean scaling → the dual carry (Devex primal pricing for the cleanup) — what the CLI
/// binary executes (`crates/einheit/src/cli/lp.rs`), with the presolve pinned by
/// [`incident_presolve`]. The incident lives on the *scaled* solve; the unscaled library [`solve`]
/// converges the same cell either way and would make every mcsched arm vacuous. The reduced
/// solution is postsolved and its objective re-read on the original model, as the library's own
/// presolve wrapper does.
fn solve_shipped(lp: &Lp, opts: &Options) -> Solution {
    let presolved = incident_presolve().presolve(lp);
    assert!(
        matches!(presolved.status, PresolveStatus::Reduced),
        "mcsched's node LP must reduce, not be decided, under the incident presolve"
    );
    let mut sol = solve_scaled(&presolved.model, &GeometricMean::default(), |m| {
        solve_with_pricing(m, opts, SparseLu::new(m.num_rows()), Devex::new())
    });
    if sol.status == Status::Optimal {
        let x = presolved.reductions.postsolve(&sol.x);
        sol.objective = lp.obj.iter().zip(&x).map(|(&c, &xj)| c * xj).sum::<f64>() + lp.obj_offset;
        sol.x = x;
    }
    sol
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

/// Same-optimum + non-vacuity on the incident cell. RED before (the cost-shift arm hit the
/// iteration cap instead of Optimal); GREEN with the dual-side strip.
#[test]
#[ignore = "known-failure: the dual-simplex levers of 2026-11-05 moved the incident model; the strip no longer fires on it"]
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
         the fall-back convergence gap",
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
         perturbation strip over its 1263 zero-objective columns is the mechanism); \
         zero repairs means the fixture no longer exercises it"
    );
    assert_eq!(
        oracle.dual_strip_rounds, 0,
        "the bound-flip carry must never take the dual-side strip (its phase 1 shifts no costs) — \
         nonzero means the default composition moved and this gate no longer pins the carry"
    );
}

/// The mechanism witness — the pre-one-shot strip (`lp.simplex.method.dual.phase1.cost_shift_strip = false`) hands the
/// whole stripped basis to the primal cleanup, which grinds mcsched past the cap on the shipped
/// (scaled) composition. This IS the red-without-the-fix run, permanently reachable through the
/// off-switch, and it proves the same-optimum arm above cannot pass vacuously: the fixture
/// demonstrably exercises the mechanism. (On the UNSCALED library `solve()` this same
/// configuration converges — do not "fix" this arm by switching it to `solve()`; that measures a
/// composition the harness never runs.)
///
/// This arm went `Optimal` on 2026-09-04, when ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's) changed the
/// presolved model; the module doc records the answer to its question (the strip is still the
/// difference on the incident model, and no measured cell of the shipped composition needs it).
/// It now solves the incident model through [`incident_presolve`].
#[test]
#[ignore = "known-failure: the dual-simplex levers of 2026-11-05 moved the incident model; the pre-strip path converges on it"]
fn one_shot_strip_grinds_mcsched_to_the_cap() {
    let lp = mcsched_node_lp();
    let sol = solve_costshift(&lp, false);
    assert_eq!(
        sol.status,
        Status::IterationLimit,
        "the pre-one-shot strip is expected to grind mcsched's primal cleanup past the \
         {GATE_MAX_ITERS}-pivot cap on the shipped scaled composition; {:?} means the mechanism \
         moved — re-examine whether the dual-side strip is still load-bearing",
        sol.status,
    );
    assert_eq!(
        sol.dual_strip_rounds, 0,
        "--set lp.simplex.method.dual.phase1.cost_shift_strip=false must keep the strip rounds off (the A arm is the pre-\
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
