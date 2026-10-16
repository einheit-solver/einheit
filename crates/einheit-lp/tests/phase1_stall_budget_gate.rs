//! **/ ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) synthetic phase-1 stall budget — correctness gate.** The shipped default
//! abandons the SYNTHETIC bound-flip phase-1 loop once it has made `PHASE1_STALL_CAP = 64`
//! consecutive pivot attempts that commit nothing, and re-solves through the cost-shift
//! fallback. It changes the answer *path* on the cells that abandon, so the oracle is
//! same-optimum, never bit-identity.
//!
//! ## Why this gate needs the cap seam
//!
//! The shipped cap never fires on a healthy solve *by construction*: every measured healthy Sprint
//! cell's high-water stall-since-commit is exactly **1**, against a bar of 64. A gate that waits
//! for the production trigger on a CI fixture therefore asserts nothing, forever, and would stay
//! green through a broken abandon path. [`DebugSeams::phase1_stall_cap`] overrides the bar to
//! exactly `n` so the abandon is reachable on afiro; `Some(1)` fires on the synthetic loop's first
//! attempt.
//!
//! ## What it is really guarding
//!
//! The abandon is an early `return` out of the middle of the dual pivot loop, and that loop moves
//! `alpha_buf` out of the driver with `mem::take`, restoring it only on the normal path. The first
//! build of this lever returned from *inside* that window and panicked with an index-out-of-bounds
//! on exactly the cells the lever targets — while a Sprint ABBA reported a beautiful 0.6055,
//! because it was timing the crash. [`abandoning_keeps_the_optimum`] walks that path on every
//! fixture in the roster, so a future edit that re-opens the window fails here instead of in a
//! benchmark.
//!
//! ## The arms
//!
//! 1. [`the_compiled_default_arms_the_budget`] — the default pin. `lp.simplex.method.dual.phase1.stall_budget = false` is the
//!    A arm of any re-race of ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause), and it only reaches the pre-flip carry while the compiled
//!    default is `true`.
//! 2. [`abandoning_keeps_the_optimum`] — same-optimum + non-vacuity (`on > 0 && off == 0`) with the
//!    cap forced to 1.
//! 3. [`the_shipped_cap_stays_out_of_a_healthy_solve`] — the negative pin, non-vacuous only because
//!    arm 2 measures the same fixtures firing: these models CAN abandon, and under the shipped cap
//!    they do not.
//!
//! Both measurement arms repeat on a hard tier (`25fv47`, `degen3`) behind `#[ignore]`, since a
//! stall budget's most plausible mis-fire is on a genuinely degenerate solve and `afiro` cannot
//! speak for one.
//!
//! A fourth arm, `the_shipped_cap_fires_once_on_a_real_grinder`, watched the **shipped** cap of 64
//! fire on `mushroom-best`. It is **retired (2026-08-20)**: measured across the ladder's 76
//! committed members, all 93 Netlib LPs and `mushroom-best` itself, the largest
//! `max_stall_since_commit` anywhere is **2** — the cap cannot be reached, so the arm had nowhere
//! to point. The mechanism stays gated by arm 2 (which forces the cap to 1); what is no longer
//! gated is whether 64 is ever *reached*, now recorded on
//! ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) as a property of the solver rather than asserted
//! of a fixture. The rationale sits above the retired arm's former position.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::simplex::{DebugSeams, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// Load a committed fixture by stem.
fn lp(stem: &str) -> Lp {
    parse_mps(&fixture(&format!("{stem}.mps"))).unwrap_or_else(|e| panic!("{stem}.mps: {e:?}"))
}

/// The fast roster — small committed LPs whose cold dual root **enters the synthetic loop**, which
/// is the only place the budget is armed. Membership is measured, not assumed: `ran14x18-disj-8`
/// is deliberately absent because its synthetic loop makes zero attempts, so at cap 1 it does not
/// abandon and would make every arm below vacuous on that row.
fn roster() -> Vec<(&'static str, Lp, FeasBand)> {
    vec![
        ("afiro", lp("afiro"), FeasBand::Absolute),
        ("adlittle", lp("adlittle"), FeasBand::Absolute),
    ]
}

/// The hard tier — real Netlib/suite solves, both measured to abandon at cap 1 and to reach the
/// carry's optimum. `degen3` is the degenerate-leg cell and the one a stall budget is most likely
/// to mis-fire on. Slow in a debug build (~30-40 s each), so they run in the nightly
/// `--run-ignored all` job rather than PR CI.
fn hard_roster() -> Vec<(&'static str, Lp, FeasBand)> {
    vec![
        ("25fv47", lp("25fv47"), FeasBand::Relative),
        ("degen3", lp("degen3"), FeasBand::Relative),
    ]
}

/// `cap = None` runs the shipped bar; `Some(n)` forces the abandon at `n` consecutive commitless
/// attempts. `budget = false` is the carry — the pre-flip behaviour `lp.simplex.method.dual.phase1.stall_budget = false`
/// reaches.
fn solve_arm(lp: &Lp, budget: bool, cap: Option<u64>) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        phase1_stall_budget: budget,
        debug: DebugSeams {
            phase1_stall_cap: cap,
            ..DebugSeams::default()
        },
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **The default pin.** ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) promoted the budget; the assertion that it is still promoted is
/// what keeps `lp.simplex.method.dual.phase1.stall_budget = false` meaning "the pre-flip carry" rather than "the default,
/// spelled twice".
#[test]
fn the_compiled_default_arms_the_budget() {
    assert!(
        Options::default().phase1_stall_budget,
        "/ ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause): the synthetic phase-1 stall budget is the shipped default",
    );
    assert_eq!(
        Options::default().debug.phase1_stall_cap,
        None,
        "production runs the shipped PHASE1_STALL_CAP — the seam is a gate-only override",
    );
}

/// **Same-optimum + non-vacuity.** With the bar forced to 1 the synthetic loop abandons on its
/// first attempt, so every model takes the cost-shift fallback and must still land the carry's
/// optimum. This is the arm that walks the early return out of the `mem::take` window.
#[track_caller]
fn assert_abandoning_keeps_the_optimum(models: Vec<(&'static str, Lp, FeasBand)>) {
    for (name, lp, band) in models {
        let carry = solve_arm(&lp, false, None);
        let abandoning = solve_arm(&lp, true, Some(1));
        assert_same_optimum(name, &lp, &carry, &abandoning, band);
        assert_lever_fired(
            abandoning.phase1_stall_abandons,
            carry.phase1_stall_abandons,
            &format!("{name}: the stall budget at cap 1"),
        );
    }
}

/// **The negative pin.** Under the shipped cap the budget must stay out of a healthy solve — same
/// answer as the carry, and no abandon. This is only evidence because the arm above measures the
/// same models firing at cap 1: they *can* abandon, and at the shipped bar they do not.
#[track_caller]
fn assert_shipped_cap_stays_out(models: Vec<(&'static str, Lp, FeasBand)>) {
    for (name, lp, band) in models {
        let carry = solve_arm(&lp, false, None);
        let shipped = solve_arm(&lp, true, None);
        assert_eq!(shipped.status, Status::Optimal, "{name}: shipped default");
        assert_same_optimum(name, &lp, &carry, &shipped, band);
        assert_eq!(
            shipped.phase1_stall_abandons, 0,
            "{name}: the shipped cap must not fire on a healthy solve — its high-water stall is \
             far below the bar",
        );
        assert!(
            shipped.max_stall_since_commit < 64,
            "{name}: high-water stall {} reached the shipped bar on a healthy solve — either the \
             model regressed into a grinder or the counter stopped resetting on commit",
            shipped.max_stall_since_commit,
        );
    }
}

#[test]
fn abandoning_keeps_the_optimum() {
    assert_abandoning_keeps_the_optimum(roster());
}

#[test]
fn the_shipped_cap_stays_out_of_a_healthy_solve() {
    assert_shipped_cap_stays_out(roster());
}

#[test]
#[ignore = "slow debug solves (25fv47, degen3); nightly --run-ignored all"]
fn abandoning_keeps_the_optimum_at_scale() {
    assert_abandoning_keeps_the_optimum(hard_roster());
}

#[test]
#[ignore = "slow debug solves (25fv47, degen3); nightly --run-ignored all"]
fn the_shipped_cap_stays_out_of_a_healthy_solve_at_scale() {
    assert_shipped_cap_stays_out(hard_roster());
}

// **RETIRED — the default path, at the SHIPPED cap, on a real grinder.** Every arm above either forces the
// bar down to 1 or asserts the budget stays *out* of a healthy solve; none of them watches the
// shipped 64 actually fire, because no committed fixture stalls that long — the healthy high-water
// mark is 1 everywhere. So the one thing the promotion changed on the default path had no
// checked-in coverage at all, and the only thing that exercised it was a shell script beside a
// standing run (2026-08-14-cruise-standing-post-stall-budget (Hypothesis — the stall budget cashes to the booked standing)).
//
// This closes that. `mushroom-best` stalls 8577 attempts without the budget, so at the compiled
// cap it abandons exactly once, and the two arms must agree on the optimum. Both halves matter:
// the abandon is the promoted behaviour, and the escape is what any re-race of ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) measures
// against.
//
// **Resolved from the benchmark cache, and a miss is a FAILURE, not a skip** — a gate that quietly
// passes when its instance is absent is the vacuous-green trap this repo has been bitten by more
// than once. `EINHEIT_GATE_ALLOW_MISSING_INSTANCES=1` waives it for a checkout without the cache.
//
// ---
//
// **RETIRED 2026-08-20. The grind this arm needs no longer happens anywhere we measure.**
//
// `mushroom-best` was chosen because it stalled **8577 consecutive commitless attempts**, so the
// compiled cap of 64 abandoned exactly once. Measured on the shipped binary, presolve ON:
//
// | corpus | instances | max `max_stall_since_commit` | reach the cap (64) |
// |---|---|---|---|
// | the ladder's committed membership | 76 | **1** | **0** |
// | Netlib | 93 | **2** (`pilot87`) | **0** |
// | `mushroom-best` itself | 1 | **1** | **0** |
//
// `mushroom-best` now reaches its first commit after **1** attempt and finishes phase 1 in 277
// iterations; the budget-on and budget-off arms are byte-identical because the cap has nothing to
// bound. There is nowhere to re-point this arm: no instance in any measured corpus can satisfy it.
//
// **Retired rather than relocated**, per
// 2026-08-20-a-guard-at-zero-reports-extinction-not-erosion (A non-vacuity guard written as `counter > 0` stays green while its coverage collapses by 97%. It reports extinction, never erosion. Assert a margin floor against the measured value instead.) — a canary moved to a fixture that
// only technically passes is worse than an honest deletion, because it stops asking the question
// while looking like it still does.
//
// **What is still covered.** The mechanism is not lost with this arm: `abandoning_keeps_the_optimum`
// forces the cap to 1, so the abandon fires by construction and the same-optimum guarantee is gated
// exactly as before; `the_shipped_cap_stays_out_of_a_healthy_solve` keeps the negative pin. What is
// lost is the evidence that the **shipped value 64** is reachable in practice — and that is now a
// recorded fact on ADR 0044 (the phase-1 grind is escaped by abandoning early, not by fixing its cause) rather than a test, because it is
// a statement about the solver, not about a fixture.
//
// **The cap itself is kept.** It is a safety net, not a performance lever: inert costs nothing, and
// it catches the regression that brings the pathology back. Same reading of the soul that kept
// ADR 0010 (The batched B⁻ᵀ DSE-recompute is the shipped default)'s dormant kernel.
