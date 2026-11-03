//! **A primal cleanup that cycles between two identical columns breaks the cycle and concludes.**
//!
//! `neos-2987310-joes` (MIPLIB, 29 015 rows × 27 837 columns) carries duplicate columns: `C10531`
//! and `C10532` have the same entries, the same cost (−1.2e7) and the same box. Its seed-0 dive's
//! third child fixes column 26460 at zero; warm-started from the second child's optimal basis
//! (stored as a fixture, the basis an interior-point crossover left at the root), the dual takes
//! one pivot and hands the primal cleanup a basis in which one of the twins is basic. The other
//! twin's reduced cost is zero in exact arithmetic and a round-off value past the tolerance in
//! floating point, so it enters, its twin leaves on a degenerate step, and the twin's reduced cost
//! is then the same round-off with the sign that lets it re-enter: the cleanup alternated the two
//! for tens of thousands of pivots without moving the objective, until the time limit. Bland's
//! rule, the termination backstop, engages only after `8·(n + m) + 200` pivots, 455 000 here. The
//! visited-basis taboo masks an entering variable whose exchange would revisit a basis on the
//! iteration right after another revisit; the node now concludes in a handful of pivots.
//!
//! `cargo nextest run -p einheit --run-ignored all -E 'test(a_cycling_primal_cleanup)'`.

use crate::common;

use common::find_in_cache;
use einheit::lp::{
    BasisStatus, Driver, LpReopt, Options, PresolveMode, Status, WarmStart, reoptimize,
};
use einheit::model::mps;

/// The third child's optimum (the dive's own reference, solved cold).
const REFERENCE: f64 = -610_791_622.173_799_5;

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
#[ignore = "cache-resident MIPLIB root (neos-2987310-joes, 17 MB); nightly --run-ignored all"]
fn a_cycling_primal_cleanup_concludes_at_the_node_optimum() {
    let Some(path) = find_in_cache("node-lp-work", "neos-2987310-joes_root.mps") else {
        panic!(
            "neos-2987310-joes_root.mps not found in the test instance cache — run `cargo run -p \
             einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = mps::parse_mps(&std::fs::read_to_string(&path).expect("read neos-2987310-joes"))
        .expect("parse neos-2987310-joes");
    let basis = basis_from_text(include_str!("../fixtures/neos-2987310-joes-s0-d2.basis"));
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());

    // The third child: the parent's two branches plus its own, absolute bounds.
    let changes = [(25056, 1.0, 1.0), (25083, 1.0, 1.0), (26460, 0.0, 0.0)];
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        // Far above the handful of pivots the node takes, far below the 455 000 after which
        // Bland's rule would end the cycle: an iteration-limit exit here is the cycle.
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
        (sol.objective - REFERENCE).abs() <= 1e-9 * (1.0 + REFERENCE.abs()),
        "objective {} vs reference {REFERENCE}",
        sol.objective
    );
    // Non-vacuity: the cleanup ran and the detector broke a cycle in it.
    assert!(sol.phases.primal2.iters > 0, "the primal cleanup never ran");
    assert!(
        sol.primal_cycle_breaks >= 1,
        "the visited-basis taboo never fired"
    );
}

/// **A cycle through several pairs of identical columns is broken too.** From the root basis an
/// interior-point crossover leaves on `neos-2987310-joes` (stored as a fixture), the seed-0 dive
/// replayed on one warm-start handle reaches its fourth child (column 25677 fixed at zero), whose
/// primal cleanup cycled through four pairs of identical columns (`C8925`/`C8926`, `C8913`/`C8914`,
/// …): masking the entering variable for one pivot moved the cycle on to the next pair, and the
/// node ran to the time limit (9,509 cleanup pivots in 10 s). An exchange a detected cycle took is
/// refused again until the next refactorization.
#[test]
#[ignore = "cache-resident MIPLIB root (neos-2987310-joes, 17 MB); nightly --run-ignored all"]
fn a_cycle_through_several_pairs_of_identical_columns_concludes() {
    let Some(path) = find_in_cache("node-lp-work", "neos-2987310-joes_root.mps") else {
        panic!(
            "neos-2987310-joes_root.mps not found in the test instance cache — run `cargo run -p \
             einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = mps::parse_mps(&std::fs::read_to_string(&path).expect("read neos-2987310-joes"))
        .expect("parse neos-2987310-joes");
    let root = basis_from_text(include_str!("../fixtures/neos-2987310-joes-ipm-root.basis"));
    assert_eq!(root.len(), lp.num_cols() + lp.num_rows());
    let steps = [
        (25056, 1.0, 1.0),
        (25083, 1.0, 1.0),
        (26460, 0.0, 0.0),
        (25677, 0.0, 0.0),
    ];
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        // Far above the node's few hundred pivots: an iteration-limit exit is the cycle.
        max_iters: 20_000,
        ..Options::default()
    };
    let mut handle = LpReopt::new();
    let mut parent = root;
    let mut breaks = 0;
    for k in 1..=steps.len() {
        let sol = handle.reoptimize(
            &lp,
            &WarmStart {
                basis: &parent,
                bound_changes: &steps[..k],
            },
            &opts,
        );
        assert_eq!(
            sol.status,
            Status::Optimal,
            "child {k}: {:?} after {} pivots",
            sol.stop_reason,
            sol.iters
        );
        breaks += sol.primal_cycle_breaks;
        parent = sol.var_status;
    }
    assert!(breaks >= 1, "the visited-basis taboo never fired");
}
