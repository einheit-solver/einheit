//! **A node whose LP ended singular in the primal cleanup, through the search's own node solve.**
//!
//! A racing search that separated cuts below its root solved one node of a multicommodity
//! network design model twice, from the node's basis and cold, and both solves ended on an
//! unrepairable singular basis; a search stops without a claim on such a node. The fixture is
//! that node: 3,036 columns and 4,402 rows, the last 2,486 of them cuts, with the basis the node
//! was started from and its bound changes. Its optimum is 11618.78254504164, the value the
//! conclusive solves here and HiGHS 1.15.1 give.
//!
//! The dual concludes on this node. The basis goes singular afterwards, in the primal that
//! cleans up once the dual has taken its perturbation off: at a degenerate vertex the exact
//! minimum-ratio test takes any blocking row whose pivot clears the feasibility tolerance, and
//! here that admits pivots of `1e-6` in columns whose largest entry is `1e9`. A few of them and
//! the factorization calls the basis singular. The Harris two-pass test, the default, takes the
//! largest pivot among the rows that block within the feasibility tolerance of the first, and
//! with it the node concludes from its basis, on a handle and cold, with no singular repair.

#![cfg(feature = "mip")]

use einheit::lp::simplex::ReoptDualForm;
use einheit::lp::solution::BasisStatus;
use einheit::lp::{
    LpReopt, Options, PresolveMode, PrimalRatioTest, Solution, Status, StopReason, WarmStart,
    reoptimize, solve,
};
use einheit::mip::{self, solve_node, solve_node_on};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

use crate::common::fixture;

/// The node's optimum.
const NODE_OPTIMUM: f64 = 11_618.782_545_041_64;

/// The node's relaxation, the basis the search started it with, and its bound changes.
fn node() -> (Model, Vec<BasisStatus>, Vec<(usize, f64, f64)>) {
    let lp = parse_mps(&fixture("node-lp-mc11-node-cuts.mps")).expect("parse");
    let basis: Vec<BasisStatus> = fixture("node-lp-mc11-node-cuts.basis")
        .trim()
        .bytes()
        .map(|b| match b {
            b'B' => BasisStatus::Basic,
            b'L' => BasisStatus::NonbasicLower,
            b'U' => BasisStatus::NonbasicUpper,
            other => panic!("unexpected basis letter {}", other as char),
        })
        .collect();
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());
    let bounds = fixture("node-lp-mc11-node-cuts.bounds")
        .lines()
        .map(|line| {
            let mut fields = line.split_whitespace();
            let mut next = || fields.next().expect("three fields a line");
            (
                next().parse().expect("a column"),
                next().parse().expect("a lower bound"),
                next().parse().expect("an upper bound"),
            )
        })
        .collect();
    (lp, basis, bounds)
}

/// The node LP options of the search.
fn node_opts() -> Options {
    Options {
        presolve: PresolveMode::Off,
        reopt_dual_form: ReoptDualForm::Off,
        ..mip::Options::default().lp.clone()
    }
}

fn assert_optimal(sol: &Solution, what: &str) {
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
    assert_eq!(sol.singular_repairs, 0, "{what} repaired a singular basis");
}

#[test]
fn the_node_concludes_under_the_search_defaults() {
    let (lp, basis, bounds) = node();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let opts = node_opts();
    assert_eq!(opts.primal_ratio_test, PrimalRatioTest::Harris);

    // From the basis the search started the node with: stateless and on a handle that holds
    // nothing yet, with no retry.
    let (sol, retried) = solve_node(&lp, &warm, &opts);
    assert!(!retried, "the warm start was retried cold");
    assert_optimal(&sol, "the node from its own basis");
    let mut handle = LpReopt::new();
    let (on_handle, retried) = solve_node_on(&mut handle, &lp, &warm, &opts);
    assert!(!retried, "the warm start on a handle was retried cold");
    assert_optimal(&on_handle, "the node from its own basis on a fresh handle");

    // Cold, which is what a retry runs.
    let mut cold = lp.clone();
    for &(col, lo, hi) in &bounds {
        cold.col_lower[col] = lo;
        cold.col_upper[col] = hi;
    }
    assert_optimal(&solve(&cold, &opts), "the cold solve");
}

/// The mechanism, on the test above's own node: under the exact minimum-ratio test the warm
/// start goes through singular repairs and ends on a basis it cannot repair. This is what the
/// Harris test removes; the day the standard test concludes here this pin goes with it.
#[test]
fn the_exact_minimum_ratio_ends_the_warm_start_singular() {
    let (lp, basis, bounds) = node();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    // The exact minimum ratio is what this test is about: it sets it.
    let standard = Options {
        primal_ratio_test: PrimalRatioTest::Standard,
        ..node_opts()
    };
    let sol = reoptimize(&lp, &warm, &standard);
    assert_eq!(
        (sol.status, sol.stop_reason),
        (Status::IterationLimit, StopReason::SingularBasis),
        "the warm start under the standard test ended {:?} after {} pivots",
        sol.stop_reason,
        sol.iters
    );
    assert!(sol.singular_repairs > 0);
}
