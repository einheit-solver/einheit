//! Correctness gate for the rounding-dive lever (the lever-gate pattern: a same-optimum
//! oracle + a non-vacuity arm). The dive changes the *path* to the answer — earlier incumbents,
//! earlier pruning — but must never change the *answer*: candidates pass the same original-model
//! verification as any leaf, so the optimum reported with the dive ON must match the lever-OFF
//! carry exactly on these hand-proven fixtures.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

fn dive_on() -> mip::Options {
    mip::Options {
        dive: true,
        // Fix-and-propagate off: it runs first at the root and would install the incumbent the
        // dive is measured on.
        fix_propagate: false,
        // The pump off too: on by default, it would supply a root point.
        pumps: vec![],
        // Root cuts off: the loop closes the cover's root, leaving no fractional root to dive from.
        root_cuts: false,
        // The heuristics queue off: on it the dive runs beside the racers, and whether a racer
        // takes the root's point before the tree closes the cover is a race; these tests are
        // about the dive itself.
        heuristic_queue: false,
        // The closed-root phase off: with no root point it would find the incumbent the dive is
        // measured on.
        closed_root: false,
        ..mip::Options::default()
    }
}

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — fractional root, MIP optimum 3 at (1, 0).
/// (On this model the naive nearest-rounding walk hits an infeasible fixing and aborts — the
/// honest-abort path — so it doubles as the "a failed dive changes nothing" case.)
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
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
fn cover() -> Model {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 2.0);
    let y = b.add_var("y", 1.0, 0.0, 2.0);
    b.add_constraint("need", &[(x, 1.0), (y, 1.0)], 1.5, f64::INFINITY);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    lp
}

#[test]
fn dive_off_spends_no_dive_solve() {
    // Switched off, the dive never spends an LP solve.
    let sol = mip::solve(
        &knapsack(),
        &mip::Options {
            dive: false,
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.dive_solves, 0);
    assert_eq!(sol.status, mip::Status::Optimal);
}

#[test]
fn same_optimum_with_dive_on() {
    // The same-optimum oracle: lever ON reproduces the carry's proven optimum exactly.
    for lp in [knapsack(), cover()] {
        let off = mip::solve(
            &lp,
            &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
        );
        let on = mip::solve(
            &lp,
            &dive_on().with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(off.status, mip::Status::Optimal);
        assert_eq!(on.status, mip::Status::Optimal);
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
    let sol = mip::solve(
        &cover(),
        &dive_on().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(sol.dive_solves > 0, "the dive never fired");
    assert_eq!(sol.status, mip::Status::Optimal);
}

#[test]
fn dive_delivers_the_first_incumbent_where_the_tree_alone_has_none() {
    // THE lever's reason to exist (the binkar10_1/enlight_hard pathology in miniature): stop the
    // search after the root alone. Without the dive there is no incumbent at all (objective NaN,
    // nothing ever pruned); with it, the root dive has already banked a verified integer point.
    // Fix-and-propagate off: on by default, it finds the cover's incumbent at the root, and this
    // test needs a root with none.
    // Root cuts off too: the loop closes the cover's root to an integral point.
    // The heuristics queue off: on it the dive runs beside the racers, and a one-node search ends
    // before any racer takes the root's point; this test needs the dive before the tree.
    let cap = mip::Options {
        node_limit: Some(1),
        fix_propagate: false,
        // The pump off too: on by default, it would supply a root point.
        pumps: vec![],
        root_cuts: false,
        heuristic_queue: false,
        // The closed-root phase off: this arm is the tree alone.
        closed_root: false,
        ..mip::Options::default()
    };
    let bare = mip::solve(
        &cover(),
        &cap.clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(bare.status, mip::Status::NodeLimit);
    assert!(
        bare.objective.is_nan(),
        "fixture drifted: the tree alone found an incumbent at the root"
    );

    let with_dive = mip::solve(
        &cover(),
        &mip::Options {
            dive: true,
            node_limit: Some(1),
            fix_propagate: false,
            // The pump off too: on by default, it would supply a root point.
            pumps: vec![],
            root_cuts: false,
            heuristic_queue: false,
            // One racer: with several the search ended once at its node limit before the dive's
            // incumbent was banked, under the parallel suite's load, and what this test pins
            // does not need a race.
            workers: Some(1),
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    // The dive's incumbent (2) meets the root bound rounded up to the integral objective
    // (ceil 1.5), so the search may close at the root as Optimal, or stop at the node limit.
    // Both outcomes are correct, and what this test pins is the incumbent the dive banked.
    assert!(
        matches!(
            with_dive.status,
            mip::Status::NodeLimit | mip::Status::Optimal
        ),
        "got {:?}",
        with_dive.status
    );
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
    let sol = mip::solve(
        &knapsack(),
        &dive_on().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 3.0).abs() < 1e-9, "got {}", sol.objective);
}
