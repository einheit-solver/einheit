//! **An infeasible node LP whose warm dual repeated a singular repair to the iteration cap.**
//!
//! The fixture is a node of a sub-MIP of a multicommodity network design model, from a search
//! that separated cuts below its root: 678 columns and 950 rows, with the basis the node was
//! started from and its bound changes. It is infeasible, and a cold solve proves that in about
//! 1,300 pivots.
//!
//! From its basis the dual finds one infeasible row with no entering column above the relative
//! small-pivot floor. The row's ray does not certify infeasibility, the row is tabooed, the dual
//! has no move left, and its give-up branch relaxes the floor once. The pivot that admits is
//! `1.5e-9` in a row whose largest entry is `206`, with a dual step of `4.9e9`; two pivots later
//! the factorization is singular. The rank-completion repair then returned the dual to the same
//! choice, a repair every six pivots: 496 in 3,000 pivots, three pivot sets in turn, and the solve
//! ran to whatever cap it was given. A repair that would repeat one this solve has already made
//! is now declined, the solve ends as a numerical failure, and the search's node solve retries
//! it cold.
//!
//! The dual also refuses a pivot that is below the resolution of its entering column
//! (`DualRatioConfig::unresolved_pivot`), and with that refusal this node no longer reaches the
//! repeated repair: its warm start concludes it infeasible. The tests of the declined repair
//! switch the refusal off; one test holds the default.

#![cfg(feature = "mip")]

use einheit::lp::simplex::ReoptDualForm;
use einheit::lp::solution::BasisStatus;
use einheit::lp::{LpReopt, Options, PresolveMode, Status, StopReason, WarmStart, reoptimize};
use einheit::mip::{self, solve_node, solve_node_on};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

use crate::common::fixture;

/// A cap the repeated repair ran to, far above what the node takes now.
const CAP: u64 = 5_000;

/// The node's relaxation, the basis the search started it with, and its bound changes.
fn node() -> (Model, Vec<BasisStatus>, Vec<(usize, f64, f64)>) {
    let lp = parse_mps(&fixture("node-lp-mc11-submip-infeasible.mps")).expect("parse");
    let basis: Vec<BasisStatus> = fixture("node-lp-mc11-submip-infeasible.basis")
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
    let bounds = fixture("node-lp-mc11-submip-infeasible.bounds")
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

/// The node LP options of the search under the cap `max_iters`, taking pivots below their
/// column's resolution: the node reaches its repeated repair only through such pivots.
fn node_opts(max_iters: u64) -> Options {
    let mut opts = search_opts(max_iters);
    opts.dual.ratio.unresolved_pivot = false;
    opts
}

/// The node LP options of the search under the cap `max_iters`.
fn search_opts(max_iters: u64) -> Options {
    Options {
        presolve: PresolveMode::Off,
        reopt_dual_form: ReoptDualForm::Off,
        max_iters,
        ..mip::Options::default().lp.clone()
    }
}

#[test]
fn the_warm_dual_concludes_the_node_when_it_refuses_unresolved_pivots() {
    let (lp, basis, bounds) = node();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let (sol, retried) = solve_node(&lp, &warm, &search_opts(CAP));
    assert!(!retried, "the warm start ended {:?}", sol.stop_reason);
    assert_eq!(
        (sol.status, sol.stop_reason),
        (Status::Infeasible, StopReason::Concluded),
        "the node ended {:?} after {} pivots",
        sol.stop_reason,
        sol.iters
    );
    assert!(sol.dual_unresolved_pivot_rejects >= 1);
    assert!(sol.iters < 2_000, "{} pivots", sol.iters);
}

#[test]
fn the_warm_dual_ends_when_a_singular_repair_would_repeat() {
    let (lp, basis, bounds) = node();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let stateless = reoptimize(&lp, &warm, &node_opts(CAP));
    let on_handle = LpReopt::new().reoptimize(&lp, &warm, &node_opts(CAP));
    for (sol, what) in [(&stateless, "stateless"), (&on_handle, "on a fresh handle")] {
        assert_eq!(
            (sol.status, sol.stop_reason),
            (Status::IterationLimit, StopReason::SingularBasis),
            "the warm start {what} ended {:?} after {} pivots and {} repairs",
            sol.stop_reason,
            sol.iters,
            sol.singular_repairs
        );
        assert!(
            sol.dual_small_pivot_relaxed,
            "the floor's relaxation is what this node is about"
        );
        // Three pivot sets take turns; the fourth repair would repeat the first.
        assert_eq!(sol.singular_repairs, 3, "{what}");
        assert!(sol.iters < 100, "{what}: {} pivots", sol.iters);
    }
}

#[test]
fn the_search_concludes_the_node_infeasible_with_one_retry() {
    let (lp, basis, bounds) = node();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let (sol, retried) = solve_node(&lp, &warm, &node_opts(CAP));
    assert!(
        retried,
        "the warm start's numerical failure is retried cold"
    );
    assert_eq!(
        (sol.status, sol.stop_reason),
        (Status::Infeasible, StopReason::Concluded),
        "the node ended {:?} after {} pivots",
        sol.stop_reason,
        sol.iters
    );
    assert!(sol.iters < 2_000, "{} pivots", sol.iters);
    let mut handle = LpReopt::new();
    let (on_handle, retried) = solve_node_on(&mut handle, &lp, &warm, &node_opts(CAP));
    assert!(retried);
    assert_eq!(on_handle.status, Status::Infeasible);
}
