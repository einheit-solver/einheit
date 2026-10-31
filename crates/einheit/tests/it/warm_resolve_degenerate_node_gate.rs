//! **A dual warm re-solve of a massively dual-degenerate node reaches the optimum.**
//!
//! `satellites2-60-fs` (MIPLIB, 16 516 rows × 35 378 columns, big-M coefficients up to 2.4e5,
//! 34 000 boxed columns of which only 741 carry a cost) branched three levels down — `ceil` on
//! columns 5870, 7982 and 2856 — is a node whose warm re-solve from the parent's optimal basis
//! used to run the 1 000 000-iteration limit and return nothing, on a node the field solves in
//! 2 361–15 176 pivots. The parent basis (the depth-2 node's optimum, reached by the dual carry
//! itself) is stored as a fixture so the gate pays no cold root solve.
//!
//! The mechanism the gate pins: the entry census sees one primal infeasibility of 2.2e-4 and the
//! near-optimal gate declines the cost perturbation; unperturbed, every pivotal row's tie group
//! then holds ~2 500 zero-reduced-cost columns and passes ~2 000 of them per pivot, each a hair
//! past its sign, until the first refactorize's recompute finds 3 387 wrong-signed boxed nonbasics
//! and flips them all — moving the primal point by 1e9 on the big-M columns, from which the loop
//! never recovers. The correction now applies the declined perturbation instead; the solve
//! reaches −30 in ~1 000 pivots. `dual_recompute_perturbations` is the firing observable.
//!
//! `cargo nextest run -p einheit --run-ignored all -E 'test(a_degenerate_warm_resolve)'`.

use crate::common;

use common::find_in_cache;
use einheit::lp::{BasisStatus, Driver, Options, PresolveMode, Status, WarmStart, reoptimize};
use einheit::model::mps;

const REFERENCE: f64 = -30.0;

fn basis_from_text(t: &str) -> Vec<BasisStatus> {
    t.trim()
        .chars()
        .map(|c| match c {
            'B' => BasisStatus::Basic,
            'L' => BasisStatus::NonbasicLower,
            'U' => BasisStatus::NonbasicUpper,
            'F' => BasisStatus::NonbasicFree,
            other => panic!("bad basis char {other:?}"),
        })
        .collect()
}

#[test]
#[ignore = "cache-resident MIPLIB root (satellites2-60-fs, 4.5 MB); nightly --run-ignored all"]
fn a_degenerate_warm_resolve_reaches_the_parent_optimum() {
    let Some(path) = find_in_cache("node-lp-work", "satellites2-60-fs_root.mps") else {
        panic!(
            "satellites2-60-fs_root.mps not found in the test instance cache — run `cargo run -p \
             einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = mps::parse_mps(&std::fs::read_to_string(&path).expect("read satellites2-60-fs"))
        .expect("parse satellites2-60-fs");
    let basis = basis_from_text(include_str!("../fixtures/satellites2-60-fs-s0-d2.basis"));
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());

    // The depth-3 node: the depth-2 parent's two `ceil` branches plus its own, absolute bounds.
    let changes = [(5870, 1.0, 1.0), (7982, 1.0, 1.0), (2856, 1.0, 1.0)];
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        // Far above the ~1 000 pivots the repaired solve takes, far below the million the
        // unrepaired one burned: an iteration-limit exit here is the storm, not a slow box.
        max_iters: 20_000,
        ..Options::default()
    };
    let sol = reoptimize(
        &lp,
        &WarmStart {
            basis: &basis,
            bound_changes: &changes,
        },
        &opts,
    );

    assert_eq!(
        sol.status,
        Status::Optimal,
        "the warm re-solve did not conclude: {:?} after {} pivots",
        sol.stop_reason,
        sol.iters
    );
    assert!(
        (sol.objective - REFERENCE).abs() <= 1e-6 * (1.0 + REFERENCE.abs()),
        "objective {} vs reference {REFERENCE}",
        sol.objective
    );
    assert_eq!(
        sol.phases.phase1.iters, 0,
        "the parent basis is dual feasible — phase 1 is a no-op"
    );
    // Non-vacuity: the entry census declined the perturbation and the recompute-time correction
    // applied it — the mechanism fired, this is not a node that happened to converge anyway.
    assert!(
        sol.dual_recompute_perturbations >= 1,
        "the declined perturbation was never applied by the recompute-time correction"
    );
}
