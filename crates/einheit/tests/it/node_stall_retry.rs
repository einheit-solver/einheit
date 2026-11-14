//! **The node a stalled search was captured on, through the search's own node solve.**
//!
//! A racing search that separated cuts at its tree nodes ended `unknown` on a fixed-charge
//! network model: one node LP had run a million pivots, the dual simplex's default cap. The
//! fixture is that node: 385 columns and 738 rows, the last 352 of them cuts, with the node's
//! bounds written in, and the basis the node was started from. Its optimum is
//! 6431.548505251177, the value einheit's presolved solve and HiGHS 1.15.1 both give.
//!
//! The cap was spent in the primal cleanup after the dual, which walked degenerate bases
//! without end; the cleanup now perturbs its way out, and `primal_cleanup_stall` pins that on
//! the cold solve. This test pins the node through [`solve_node`] and [`solve_node_on`]: from
//! the basis the search started it with it concludes at the optimum with no retry, and a cold
//! solve on a Devex framework, which is what [`solve_node`] runs when a node does stall on the
//! default cap, concludes there too. The rule that decides that retry is pinned beside it in
//! `mip::driver`'s own tests.

#![cfg(feature = "mip")]

use einheit::lp::solution::BasisStatus;
use einheit::lp::{
    Driver, EdgeWeightMode, LpReopt, Options, PresolveMode, Status, StopReason, WarmStart, solve,
};
use einheit::mip::{solve_node, solve_node_on};
use einheit::model::mps::parse_mps;

use crate::common::fixture;

/// The node's optimum.
const NODE_OPTIMUM: f64 = 6_431.548_505_251_177;

/// A cap far above what the node takes: a few hundred pivots from its basis, about a
/// thousand cold.
const CAP: u64 = 20_000;

fn basis() -> Vec<BasisStatus> {
    fixture("node-lp-fcn-berlin-80-cuts.basis")
        .trim()
        .bytes()
        .map(|b| match b {
            b'B' => BasisStatus::Basic,
            b'L' => BasisStatus::NonbasicLower,
            b'U' => BasisStatus::NonbasicUpper,
            other => panic!("unexpected basis letter {}", other as char),
        })
        .collect()
}

/// The node LP options of the search: the dual driver on the model as given.
fn node_opts(max_iters: u64) -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        max_iters,
        ..Options::default()
    }
}

fn assert_optimal(sol: &einheit::lp::Solution, what: &str) {
    assert_eq!(
        (sol.status, sol.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "{what} ended {:?} after {} pivots",
        sol.stop_reason,
        sol.iters
    );
    assert!(
        (sol.objective - NODE_OPTIMUM).abs() <= 1e-6 * NODE_OPTIMUM.abs(),
        "{what} reports {}, the node's optimum is {NODE_OPTIMUM}",
        sol.objective
    );
}

#[test]
fn the_captured_node_concludes_from_its_basis_and_cold_under_devex() {
    let lp = parse_mps(&fixture("node-lp-fcn-berlin-80-cuts.mps")).expect("parse");
    let basis = basis();
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());

    // From the basis the search started the node with, the node concludes with no retry,
    // stateless and on a handle that holds nothing yet.
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &[],
    };
    let (sol, retried) = solve_node(&lp, &warm, &node_opts(CAP));
    assert!(!retried);
    assert_optimal(&sol, "the node from its own basis");
    let mut handle = LpReopt::new();
    let (on_handle, retried) = solve_node_on(&mut handle, &lp, &warm, &node_opts(CAP));
    assert!(!retried);
    assert_optimal(&on_handle, "the node from its own basis on a fresh handle");

    // What a retry after a stall runs: the cold solve on a Devex framework concludes at the
    // optimum, as the cold solve under the default pricing now does.
    let devex = Options {
        edge_weight: EdgeWeightMode::DualDevex,
        ..node_opts(CAP)
    };
    assert_optimal(&solve(&lp, &devex), "the cold solve under Devex");
    assert_optimal(&solve(&lp, &node_opts(CAP)), "the cold solve");
}
