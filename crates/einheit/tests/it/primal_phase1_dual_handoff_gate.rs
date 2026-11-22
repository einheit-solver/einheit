//! **A primal phase 1 that cannot prove infeasibility hands the model to the dual driver.**
//!
//! Primal phase 1 declares `Infeasible` only with a ray that passes the Farkas check. On Netlib's
//! infeasible `cplex2` under the primal driver its phase 1 stalls after 325 pivots with 84 rows of
//! its ray pointing at an infinite bound, each with a weight near 7.5e6, so no ray certifies and
//! the solve used to end at the iteration limit on an infeasible point. The cold entry now runs
//! the dual driver on such a solve, which proves the model infeasible with a ray it verifies.

use einheit::lp::simplex::{Driver, Options, solve};
use einheit::lp::solution::Status;
use einheit::mps::parse_mps;

use crate::common;

use common::find_in_cache;

fn cplex2() -> einheit::Model {
    let Some(path) = find_in_cache("infeas", "cplex2.mps") else {
        panic!(
            "cplex2.mps not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (the gate must not pass vacuously)"
        );
    };
    parse_mps(&std::fs::read_to_string(&path).expect("read cplex2.mps")).expect("cplex2 parses")
}

/// `cargo nextest run --run-ignored all -E 'test(cplex2_is_proved_infeasible_under_the_primal_driver)'`.
#[test]
#[ignore = "cache-only instance (Netlib infeas/cplex2); nightly --run-ignored all"]
fn cplex2_is_proved_infeasible_under_the_primal_driver() {
    let lp = cplex2();
    let primal = solve(
        &lp,
        &Options {
            driver: Driver::Primal,
            ..Options::default()
        },
    );
    assert_eq!(
        primal.status,
        Status::Infeasible,
        "{:?}",
        primal.stop_reason
    );
    assert!(
        primal.phase1_dual_handoff,
        "the dual driver must be what proved it: primal phase 1 alone does not certify cplex2"
    );
    let dual = solve(&lp, &Options::default());
    assert_eq!(dual.status, Status::Infeasible);
    assert!(!dual.phase1_dual_handoff, "a dual solve hands nothing over");
}
