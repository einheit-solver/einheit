//! **The primal cleanup's stall at a degenerate vertex.**
//!
//! The fixture is a node LP of a fixed-charge network model with the node's bounds written in and
//! 352 cut rows below the root: 385 columns, 738 rows. Solved cold by the dual simplex with
//! presolve off, its dual phases end in about 400 pivots, and the primal cleanup that removes the
//! dual infeasibilities left when the cost perturbation comes off then walks the bases of one
//! degenerate vertex: thousands of zero-length pivots, almost none of them back to a basis it
//! visited, so the cycle detector never fires. Without a way out it ran to the iteration cap
//! (a million pivots at the default). Phase 2 now widens the basic variables' bounds once it has
//! made as many zero-length pivots in a row as the basis has rows, and the solve is optimal at
//! the node's optimum, the value einheit's presolved solve and HiGHS 1.15.1 both give.
//!
//! The walk is the exact minimum-ratio test's. Under the Harris test, the default of the primal
//! loops, the cleanup of this node does not stall at all; the second test pins that the default
//! reaches the same optimum.

use einheit::lp::{
    Driver, Options, PresolveMode, PrimalRatioTest, Solution, Status, StopReason, solve,
};
use einheit::model::mps::parse_mps;

use crate::common::fixture;

/// The node's optimum.
const NODE_OPTIMUM: f64 = 6_431.548_505_251_177;

/// The cold dual solve of the node under the primal ratio test `ratio`.
fn solve_node_cold(ratio: PrimalRatioTest) -> Solution {
    let lp = parse_mps(&fixture("node-lp-fcn-berlin-80-cuts.mps")).expect("parse");
    solve(
        &lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            primal_ratio_test: ratio,
            // The stall ran to any cap; the solve now ends in about 1,200 pivots.
            max_iters: 20_000,
            ..Options::default()
        },
    )
}

fn assert_node_optimum(sol: &Solution) {
    assert_eq!(
        (sol.status, sol.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "ended {:?} after {} pivots",
        sol.stop_reason,
        sol.iters
    );
    assert!(
        (sol.objective - NODE_OPTIMUM).abs() <= 1e-6 * NODE_OPTIMUM.abs(),
        "reports {}, the node's optimum is {NODE_OPTIMUM}",
        sol.objective
    );
}

#[test]
fn the_cleanups_stall_at_a_degenerate_vertex_ends_at_the_optimum() {
    // The stall is the exact minimum-ratio test's walk, so the test sets it: under the default
    // Harris test this cleanup never stalls and the widening below would not be exercised.
    let sol = solve_node_cold(PrimalRatioTest::Standard);
    assert_node_optimum(&sol);
    assert!(
        sol.primal_stall_perturbations >= 1,
        "the cleanup ended without widening the bounds: the stall did not happen on this path"
    );
}

#[test]
fn the_default_cleanup_reaches_the_same_optimum() {
    let sol = solve_node_cold(Options::default().primal_ratio_test);
    assert_node_optimum(&sol);
}
