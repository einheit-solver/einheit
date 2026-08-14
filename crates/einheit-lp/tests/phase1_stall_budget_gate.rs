//! **#1553 / ADR 0044 synthetic phase-1 stall budget — correctness gate.** The shipped default
//! abandons the SYNTHETIC bound-flip phase-1 loop once it has made `PHASE1_STALL_CAP = 64`
//! consecutive pivot attempts that commit nothing, and re-solves through the #16 cost-shift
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
//! 1. [`the_compiled_default_arms_the_budget`] — the default pin. `--no-phase1-stall-budget` is the
//!    A arm of any re-race of ADR 0044, and it only reaches the pre-flip carry while the compiled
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

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{DebugSeams, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};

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
/// attempts. `budget = false` is the carry — the pre-flip behaviour `--no-phase1-stall-budget`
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

/// **The default pin.** ADR 0044 promoted the budget; the assertion that it is still promoted is
/// what keeps `--no-phase1-stall-budget` meaning "the pre-flip carry" rather than "the default,
/// spelled twice".
#[test]
fn the_compiled_default_arms_the_budget() {
    assert!(
        Options::default().phase1_stall_budget,
        "#1553 / ADR 0044: the synthetic phase-1 stall budget is the shipped default",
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

/// **The default path, at the SHIPPED cap, on a real grinder.** Every arm above either forces the
/// bar down to 1 or asserts the budget stays *out* of a healthy solve; none of them watches the
/// shipped 64 actually fire, because no committed fixture stalls that long — the healthy high-water
/// mark is 1 everywhere. So the one thing the promotion changed on the default path had no
/// checked-in coverage at all, and the only thing that exercised it was a shell script beside a
/// standing run ([[2026-08-14-cruise-standing-post-stall-budget]]).
///
/// This closes that. `mushroom-best` stalls 8577 attempts without the budget, so at the compiled
/// cap it abandons exactly once, and the two arms must agree on the optimum. Both halves matter:
/// the abandon is the promoted behaviour, and the escape is what any re-race of ADR 0044 measures
/// against.
///
/// **Resolved from the benchmark cache, and a miss is a FAILURE, not a skip** — a gate that quietly
/// passes when its instance is absent is the vacuous-green trap this repo has been bitten by more
/// than once. `EINHEIT_GATE_ALLOW_MISSING_INSTANCES=1` waives it for a checkout without the cache.
#[test]
#[ignore = "cache-resident grinder, slow in debug; nightly --run-ignored all"]
fn the_shipped_cap_fires_once_on_a_real_grinder() {
    let allow_missing = matches!(
        std::env::var("EINHEIT_GATE_ALLOW_MISSING_INSTANCES").as_deref(),
        Ok("1") | Ok("true") | Ok("yes"),
    );
    let Some(path) = common::find_in_cache("miplib", "mushroom-best.mps") else {
        assert!(
            allow_missing,
            "mushroom-best.mps not found in any probed benchmarks/cache/miplib — this gate covers \
             the shipped cap on the default path and cannot do so without it. Set \
             EINHEIT_GATE_ALLOW_MISSING_INSTANCES=1 only if this checkout has no cache.",
        );
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read mushroom-best.mps"))
        .expect("mushroom-best.mps must parse");

    // **Presolve ON here, unlike every other arm in this file.** The grind this cell is famous for
    // — 8577 consecutive commitless attempts — was measured under presolve ON, which is the regime
    // the promotion's ABBA and the field standing both run. Solving it presolve-OFF would be a
    // different model and the natural 64-stall might never occur, which would make the assertions
    // below fail for a reason that has nothing to do with the budget.
    let arm = |budget: bool| {
        solve(
            &lp,
            &Options {
                presolve: PresolveMode::On,
                phase1_stall_budget: budget,
                ..Options::default()
            },
        )
    };
    let shipped = arm(true); // the compiled default: cap 64
    let carry = arm(false); // `--no-phase1-stall-budget`

    assert_same_optimum("mushroom-best", &lp, &carry, &shipped, FeasBand::Relative);
    assert_lever_fired(
        shipped.phase1_stall_abandons,
        carry.phase1_stall_abandons,
        "the SHIPPED cap on mushroom-best",
    );
    assert_eq!(
        shipped.phase1_stall_abandons, 1,
        "the budget must abandon exactly once — a second abandon means the retry re-entered \
         bound-flip phase 1 and the fallback is looping",
    );
    // The counter is a solve-wide high-water mark and is NOT reset by the abandon, so the retry's
    // first attempt bumps it once more before its first commit: it reads cap+1, not cap. Asserted
    // rather than described, because the off-by-one looks like a bug when read cold.
    assert_eq!(
        shipped.max_stall_since_commit, 65,
        "expected the shipped cap (64) plus the retry's first uncommitted attempt",
    );
    assert!(
        carry.max_stall_since_commit > 8000,
        "the escape must still grind — {} is too short for this cell, so the arms are not \
         measuring the abandon",
        carry.max_stall_since_commit,
    );
}
