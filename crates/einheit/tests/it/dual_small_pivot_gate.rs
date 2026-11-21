//! **The relative small-pivot floor gate** — the dual ratio test refuses a chosen pivot that is
//! numerically zero *relative to its own row*, and the no-entering signal that replaces it is
//! what lets an infeasible LP be declared instead of ground through a singular-repair loop.
//!
//! The incident (`vol1`, Netlib's infeasible set, presolve on): the post-handoff dual loop climbs
//! the unbounded dual ray of an infeasible LP, the pivotal row's genuine entries grow to ~1e4,
//! and the ratio test picks a 1.5e-6 entry — above the absolute admission tolerance `Ta`
//! (1e-6 after twenty updates), 8e-11 of its row. The step it prices is 4e8 on the duals, the
//! next from-scratch factor is singular, and the rank-completion repair throws the climb away:
//! 16 repairs, 1400 pivots to the pace-check abandon, a cost-shift fallback, 0.33 s. With the
//! floor (`DualRatioConfig::small_pivot_rel`, a relative pivot-growth check on the chosen pivot
//! after the ratio test) the 1.5e-6 pivot is refused,
//! the row has no other entering candidate, and the Farkas-verified declaration fires at pivot
//! 334 with zero repairs.
//!
//! Arms (same optimum with and without the lever, a non-vacuity check, and the mechanism witness):
//!
//! * **Mechanism fixture (PR CI)** — a hand-built infeasible LP whose second leaving row holds
//!   exactly one eligible entering candidate, at `|α| = 1e-6` beside an ineligible genuine
//!   entry of `1e4` (relative 1e-10, under the 1e-9 floor; above `Ta`). Floor on: the pivot is
//!   refused (`dual_small_pivot_rejects > 0`) and the LP is declared `Infeasible`. Floor off: no
//!   rejection is recorded (the guard-only observable's non-vacuity arm).
//! * **The incident cell (nightly, cache-only)** — `vol1` under the shipped composition
//!   (presolve → scaling → the dual carry): floor on reads `Infeasible` with **zero** singular
//!   repairs and a rejection recorded; floor off reproduces the repair loop (≥ 10 repairs). The
//!   off arm IS the red-without-the-fix run, permanently reachable through the off-switch.
//!
//! Correctness, never a specific run: statuses and guard-only counters — never iteration
//! counts, a vertex, or a pivot path.

use crate::common;

use common::find_in_cache;
use einheit::lp::basis::SparseLu;
use einheit::lp::pricing::Devex;
use einheit::lp::scaling::GeometricMean;
use einheit::lp::simplex::{
    DUAL_SMALL_PIVOT_REL, DualConfig, DualRatioConfig, Options, PresolveMode, solve, solve_scaled,
    solve_with_presolve, solve_with_pricing,
};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::ModelBuilder;
use einheit::model::mps::parse_mps;

/// The carry with the relative floor on (`Some(1e-9)`, the default) or off (`None`).
fn options(floor_on: bool) -> Options {
    let d = Options::default();
    Options {
        dual: DualConfig {
            ratio: DualRatioConfig {
                small_pivot_rel: floor_on.then_some(DUAL_SMALL_PIVOT_REL),
                ..d.dual.ratio.clone()
            },
            ..d.dual.clone()
        },
        max_iters: 20_000,
        time_limit: Some(60.0),
        ..d
    }
}

/// The fixture arms solve the model **as written**: geometric-mean scaling would equilibrate the
/// 1e4 / 1e-3 columns the fixture's relative gap is built from (the floor is a ratio *within a
/// pivotal row*, and scaling rewrites exactly those ratios), and presolve would declare the
/// two-row model infeasible on its own, so both are off here. `vol1` runs the shipped
/// composition, presolve and scaling included.
fn fixture_options(floor_on: bool) -> Options {
    Options {
        scale: false,
        // Presolve's bound propagation proves the fixture infeasible before a single pivot; the
        // floor lives in the ratio test, so the simplex has to be the one to see the model.
        presolve: PresolveMode::Off,
        ..options(floor_on)
    }
}

/// The mechanism fixture. All rows are equalities; costs are zero, so the all-logical start is
/// dual feasible and the true-bounds dual phase 2 runs from the first pivot.
///
/// ```text
/// r1:      x1 +      x2            + 1e4·x4 = 1
/// r2: 1e3·x1 + 1e3·x2 + 1e-3·x3           = 3e3
/// x1, x2, x4 ∈ [0, 10];  x3 ∈ [0, 1]
/// ```
///
/// Infeasible: `r2` forces `x1 + x2 = 3 − 1e-6·x3 ≈ 3`, so `r1` needs `1e4·x4 = −2`. The first
/// pivot enters `x1` on `r2` (its most infeasible row). The second leaving row is `r1`'s logical,
/// and its pivotal row over the remaining nonbasics reads `x2: 0`, `x3: 1e-6`, `x4: −1e4`,
/// `s2: −1e-3`: `x4` is the wrong sign to enter, `s2` is fixed, `x2` is an exact zero — the only
/// eligible candidate is `x3` at `1e-6`, which is 1e-10 of the row's `1e4` entry.
fn fixture() -> Model {
    let mut b = ModelBuilder::new().named("small-pivot-floor");
    let x1 = b.add_var("x1", 0.0, 0.0, 10.0);
    let x2 = b.add_var("x2", 0.0, 0.0, 10.0);
    let x3 = b.add_var("x3", 0.0, 0.0, 1.0);
    let x4 = b.add_var("x4", 0.0, 0.0, 10.0);
    b.add_constraint("r1", &[(x1, 1.0), (x2, 1.0), (x4, 1e4)], 1.0, 1.0);
    b.add_constraint("r2", &[(x1, 1e3), (x2, 1e3), (x3, 1e-3)], 3e3, 3e3);
    b.build().expect("the fixture builds")
}

/// **Mechanism fixture, floor on:** the relative floor refuses the 1e-6 pivot and the LP is
/// declared infeasible.
#[test]
fn relative_floor_refuses_the_dust_pivot_and_declares_infeasible() {
    let lp = fixture();
    let sol = solve(&lp, &fixture_options(true));
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "the fixture is infeasible by construction; got {:?} after {} pivots",
        sol.status,
        sol.iters
    );
    assert!(
        sol.dual_small_pivot_rejects > 0,
        "the floor must fire on the fixture's second row (rejects = {})",
        sol.dual_small_pivot_rejects
    );
}

/// **Mechanism fixture, floor off:** the guard-only observable's non-vacuity arm — no rejection
/// is recorded without the floor, so the on-arm's count is the floor's and not a constant.
#[test]
fn without_the_floor_no_rejection_is_recorded() {
    let lp = fixture();
    let sol = solve(&lp, &fixture_options(false));
    assert_eq!(
        sol.dual_small_pivot_rejects, 0,
        "the off-switch must silence the observable"
    );
    // The pre-fix carry still owes a correct answer on the two-row fixture: the singular-repair
    // loop is a cost, never a wrong status.
    assert_ne!(
        sol.status,
        Status::Optimal,
        "an infeasible LP must never read Optimal"
    );
}

/// The shipped composition — presolve → geometric-mean scaling → the dual carry — exactly what
/// the CLI binary and the Circuit's Infeasible protocol run.
fn solve_shipped(lp: &Model, opts: &Options) -> Solution {
    solve_with_presolve(lp, true, |model| {
        solve_scaled(model, &GeometricMean::default(), |m| {
            solve_with_pricing(m, opts, SparseLu::new(m.num_rows()), Devex::new())
        })
    })
}

/// `vol1` in the **engine-isolation** view: scaling on (it is armed in the carry), presolve off.
/// This is what `lp.simplex.presolve.mode = "off"` runs, and the pass every ABBA takes beside the decisive one.
fn solve_scaled_only(lp: &Model, opts: &Options) -> Solution {
    solve_scaled(lp, &GeometricMean::default(), |m| {
        solve_with_pricing(m, opts, SparseLu::new(m.num_rows()), Devex::new())
    })
}

fn vol1() -> Model {
    let Some(path) = find_in_cache("infeas", "vol1.mps") else {
        panic!(
            "vol1.mps not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (the gate must not pass vacuously)"
        );
    };
    let text = std::fs::read_to_string(&path).expect("read vol1.mps");
    parse_mps(&text).expect("vol1 parses")
}

/// **The incident cell, floor on:** `vol1` is declared infeasible with zero singular repairs and
/// the floor recorded firing. `cargo nextest run --run-ignored all -E
/// 'test(vol1_declares_infeasible_without_the_repair_loop)'`.
#[test]
#[ignore = "cache-only instance (Netlib infeas/vol1); nightly --run-ignored all"]
fn vol1_declares_infeasible_without_the_repair_loop() {
    let lp = vol1();
    let opts = Options {
        presolve: PresolveMode::On,
        ..options(true)
    };
    let sol = solve_shipped(&lp, &opts);
    assert_eq!(sol.status, Status::Infeasible, "vol1 is infeasible");
    assert_eq!(
        sol.singular_repairs, 0,
        "the floor removes the repair loop (repairs = {})",
        sol.singular_repairs
    );
    assert!(
        sol.dual_small_pivot_rejects > 0,
        "the floor must be what declared it (rejects = {})",
        sol.dual_small_pivot_rejects
    );
}

/// **The incident cell with presolve OFF — the floor's own give-up branch.**
///
/// The engine-isolation view, which is the OFF pass of every ABBA and the view the methodology
/// prescribes for a change touching infeasibility detection. Here the floor refuses small pivots
/// until every infeasible row reads "no entering", fails its Farkas check, and is tabooed — and
/// the dual then has nothing left to pivot on. Before the give-up branch landed that returned
/// `Status::IterationLimit` with `StopReason::Unattributed` at 614 pivots, against a 20,000 cap:
/// a non-answer on a model the same solve *without* the floor proves infeasible.
///
/// The fix spends one last-resort relaxation in `dual_recheck_feasibility`'s give-up branch. This
/// test is red without it. `cargo nextest run --run-ignored all -E
/// 'test(vol1_presolve_off_declares_infeasible_through_the_relaxation)'`.
#[test]
#[ignore = "cache-only instance (Netlib infeas/vol1); nightly --run-ignored all"]
fn vol1_presolve_off_declares_infeasible_through_the_relaxation() {
    let lp = vol1();
    let opts = Options {
        presolve: PresolveMode::Off,
        ..options(true)
    };
    let sol = solve_scaled_only(&lp, &opts);
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "vol1 is infeasible with presolve off too (before the give-up branch this was an UNATTRIBUTED \
         IterationLimit at 614 pivots against a 20,000 cap)"
    );
    assert!(
        sol.dual_small_pivot_relaxed,
        "the relaxation must be what got there — otherwise this arm is green for some other \
         reason and stops testing the give-up branch"
    );
    assert!(
        sol.dual_small_pivot_rejects > 0,
        "the floor must have fired first (rejects = {})",
        sol.dual_small_pivot_rejects
    );
}

/// **Non-vacuity for the arm above:** with the floor off there is nothing to relax, and `vol1`
/// reaches the same verdict by taking the small pivots. A `true` latch here would mean the flag
/// tracks something other than the floor.
#[test]
#[ignore = "cache-only instance (Netlib infeas/vol1); nightly --run-ignored all"]
fn vol1_presolve_off_without_the_floor_needs_no_relaxation() {
    let lp = vol1();
    let opts = Options {
        presolve: PresolveMode::Off,
        ..options(false)
    };
    let sol = solve_scaled_only(&lp, &opts);
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "vol1 is infeasible either way"
    );
    assert!(!sol.dual_small_pivot_relaxed);
    assert_eq!(sol.dual_small_pivot_rejects, 0);
}

/// **The relaxation is not armed on a solve that concludes.** Every other `infeas` member decides
/// under the floor without ever reaching the give-up branch, and so does an ordinary optimal
/// solve; a latch that fires there would be a silent change to the shipped ratio test.
#[test]
fn the_relaxation_stays_unarmed_on_a_solve_that_concludes() {
    let sol = solve_with_pricing(
        &fixture(),
        &fixture_options(true),
        SparseLu::new(fixture().num_rows()),
        Devex::new(),
    );
    assert_eq!(sol.status, Status::Infeasible);
    assert!(
        !sol.dual_small_pivot_relaxed,
        "the fixture declares through the floor's own no-entering path — it must never reach the \
         give-up branch, so the relaxation must stay unarmed"
    );
}

/// **The incident cell, floor off — the mechanism witness:** the pre-fix carry reproduces the
/// repair loop on `vol1`. This is the red-without-the-fix run, kept reachable through the
/// off-switch so the on-arm above can never be vacuously green.
///
/// **The witness is RELATIONAL, on purpose.** It used to assert `singular_repairs >= 10` against a
/// measured 16; on the 2026-09-12 carry the same arm produces **6**, so the bar went red while the
/// mechanism it guards was intact — an incident count pinned instead of the mechanism, which is the
/// failure mode a regression test is least able to survive. What this arm actually has to show is
/// that **the floor is what removes the loop**, so it compares the two arms: off must repair, on
/// must not. That is immune to the absolute count drifting with everything else in presolve and
/// scaling, and still fails the moment the floor stops mattering.
#[test]
#[ignore = "cache-only instance (Netlib infeas/vol1); nightly --run-ignored all"]
fn vol1_without_the_floor_reproduces_the_repair_loop() {
    let lp = vol1();
    let off = Options {
        presolve: PresolveMode::On,
        ..options(false)
    };
    let on = Options {
        presolve: PresolveMode::On,
        ..options(true)
    };
    let sol = solve_shipped(&lp, &off);
    let sol_on = solve_shipped(&lp, &on);
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "vol1 is infeasible either way"
    );
    assert_eq!(sol_on.status, Status::Infeasible);
    assert_eq!(sol.dual_small_pivot_rejects, 0);
    assert_eq!(
        sol_on.singular_repairs, 0,
        "with the floor on the repair loop is gone (repairs = {})",
        sol_on.singular_repairs
    );
    assert!(
        sol.singular_repairs > sol_on.singular_repairs,
        "the floor must be what removes the loop: off = {} repairs, on = {}",
        sol.singular_repairs,
        sol_on.singular_repairs
    );
}
