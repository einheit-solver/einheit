//! Correctness gate for the rounding-dive lever (the lever-gate pattern: a same-optimum
//! oracle + a non-vacuity arm). The dive changes the *path* to the answer — earlier incumbents,
//! earlier pruning — but must never change the *answer*: candidates pass the same original-model
//! verification as any leaf, so the optimum reported with the dive ON must match the lever-OFF
//! carry exactly on these hand-proven fixtures.

use einheit_lp::{Lp, LpBuilder, Sense, VarType};
use einheit_mip::{MipOptions, MipStatus, solve_mip};

fn dive_on() -> MipOptions {
    MipOptions {
        dive: true,
        // Fix-and-propagate off: it runs first at the root and would install the incumbent the
        // dive is measured on.
        fix_propagate: false,
        // Root cuts off: the loop closes the cover's root, leaving no fractional root to dive from.
        root_cuts: false,
        ..MipOptions::default()
    }
}

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — fractional root, MIP optimum 3 at (1, 0).
/// (On this model the naive nearest-rounding walk hits an infeasible fixing and aborts — the
/// honest-abort path — so it doubles as the "a failed dive changes nothing" case.)
fn knapsack() -> Lp {
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// min x + y  s.t.  x + y ≥ 1.5,  x, y ∈ [0, 2] integer — fractional root (a vertex carries one
/// variable at 1.5), MIP optimum 2. Nearest-rounding SUCCEEDS here (1.5 → 2 keeps the row
/// feasible, the follow-up LP goes integral), so the dive provably lands an incumbent.
fn cover() -> Lp {
    let mut b = LpBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 2.0);
    let y = b.add_var("y", 1.0, 0.0, 2.0);
    b.add_constraint("need", &[(x, 1.0), (y, 1.0)], 1.5, f64::INFINITY);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    lp
}

#[test]
fn dive_is_off_by_default() {
    // The carry is untouched: default options never spend a dive LP solve.
    let sol = solve_mip(&knapsack(), &MipOptions::default());
    assert_eq!(sol.dive_solves, 0);
    assert_eq!(sol.status, MipStatus::Optimal);
}

#[test]
fn same_optimum_with_dive_on() {
    // The same-optimum oracle: lever ON reproduces the carry's proven optimum exactly.
    for lp in [knapsack(), cover()] {
        let off = solve_mip(&lp, &MipOptions::default());
        let on = solve_mip(&lp, &dive_on());
        assert_eq!(off.status, MipStatus::Optimal);
        assert_eq!(on.status, MipStatus::Optimal);
        assert!(
            (on.objective - off.objective).abs() < 1e-9,
            "dive changed the optimum: {} vs {}",
            on.objective,
            off.objective
        );
    }
}

#[test]
fn dive_fires_on_a_fractional_root() {
    // Non-vacuity: the lever demonstrably ran (spent LP solves) when enabled on a fractional root.
    let sol = solve_mip(&cover(), &dive_on());
    assert!(sol.dive_solves > 0, "the dive never fired");
    assert_eq!(sol.status, MipStatus::Optimal);
}

#[test]
fn dive_delivers_the_first_incumbent_where_the_tree_alone_has_none() {
    // THE lever's reason to exist (the binkar10_1/enlight_hard pathology in miniature): stop the
    // search after the root alone. Without the dive there is no incumbent at all (objective NaN,
    // nothing ever pruned); with it, the root dive has already banked a verified integer point.
    // Fix-and-propagate off: on by default, it finds the cover's incumbent at the root, and this
    // test needs a root with none.
    // Root cuts off too: the loop closes the cover's root to an integral point.
    let cap = MipOptions {
        node_limit: Some(1),
        fix_propagate: false,
        root_cuts: false,
        ..MipOptions::default()
    };
    let bare = solve_mip(&cover(), &cap);
    assert_eq!(bare.status, MipStatus::NodeLimit);
    assert!(
        bare.objective.is_nan(),
        "fixture drifted: the tree alone found an incumbent at the root"
    );

    let with_dive = solve_mip(
        &cover(),
        &MipOptions {
            dive: true,
            node_limit: Some(1),
            fix_propagate: false,
            root_cuts: false,
            ..MipOptions::default()
        },
    );
    assert_eq!(with_dive.status, MipStatus::NodeLimit);
    assert!(
        (with_dive.objective - 2.0).abs() < 1e-9,
        "the root dive must land the verified optimum-value incumbent, got {}",
        with_dive.objective
    );
    assert!(with_dive.dive_solves > 0);
}

#[test]
fn failed_dive_changes_nothing() {
    // knapsack's nearest-rounding walk goes infeasible: the dive aborts honestly, the search
    // proceeds exactly as the carry and still proves the same optimum.
    let sol = solve_mip(&knapsack(), &dive_on());
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!((sol.objective - 3.0).abs() < 1e-9, "got {}", sol.objective);
}
