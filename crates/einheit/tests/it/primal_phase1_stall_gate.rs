//! **Primal phase 1 breaks a stall at a degenerate vertex by widening the basic bounds.**
//!
//! On Netlib's infeasible `klein2` and `klein3` the primal driver's phase 1 held its sum of
//! infeasibilities flat for thousands of pivots (1,918.5 for 4,500 on `klein2`) and ran to the
//! 1,000,000-iteration cap. After as many pivots in a row as the basis has rows that leave the sum
//! where it was, phase 1 now widens the basic variables' bounds by a small random amount, as phase
//! 2 does, and puts the true bounds back before it reads feasibility or a certificate. Both
//! models are then proved infeasible in phase 1 with a certified ray, without the hand-off to the
//! dual driver. `cplex2`, whose stalled phase 1 ended without a certificate and was handed to the
//! dual driver, is proved the same way.

use crate::common;

use common::find_in_cache;
use einheit::lp::simplex::{Driver, Options, solve};
use einheit::lp::solution::Status;
use einheit::mps::parse_mps;

fn model(name: &str) -> einheit::Model {
    let file = format!("{name}.mps");
    let Some(path) = find_in_cache("infeas", &file) else {
        panic!(
            "{file} not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (the gate must not pass vacuously)"
        );
    };
    parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parses")
}

/// `cargo nextest run --run-ignored all -E 'test(the_stalled_models_are_proved_infeasible_in_primal_phase_1)'`.
#[test]
#[ignore = "cache-only instances (Netlib infeas/klein2, klein3, cplex2); nightly --run-ignored all"]
fn the_stalled_models_are_proved_infeasible_in_primal_phase_1() {
    let opts = Options {
        driver: Driver::Primal,
        // Far below the old cap: the stall is broken in a few thousand pivots, not a million.
        max_iters: 50_000,
        ..Options::default()
    };
    for name in ["klein2", "klein3", "cplex2"] {
        let sol = solve(&model(name), &opts);
        assert_eq!(
            sol.status,
            Status::Infeasible,
            "{name}: {:?}",
            sol.stop_reason
        );
        assert!(
            sol.primal_stall_perturbations > 0,
            "{name}: phase 1 must have broken a stall for this gate to read it"
        );
        assert!(
            !sol.phase1_dual_handoff,
            "{name}: phase 1 itself proves it, without the dual driver"
        );
    }
}
