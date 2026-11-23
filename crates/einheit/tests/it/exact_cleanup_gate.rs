//! **An optimum read past the tolerance's objective error is cleaned up exactly.**
//!
//! The optimality tolerance bounds each reduced cost, not their sum. On Mészáros `delf000` the
//! dual simplex ended `Optimal` with wrong-signed reduced costs below the tolerance on boxed
//! columns whose ranges together let 4.4e-6 of objective through (3.076312045469 against the
//! reference 3.076298389112); on `delf002` the cost-shift phase 1 ended 1.4e-6 above its optimum
//! the same way. When that summed effect exceeds 1e-9 of the objective, the solver now runs one
//! more primal pass pricing at a millionth of the tolerance, and both models reach their
//! reference optimum on both phase-1 paths.

use crate::common;

use common::find_in_cache;
use einheit::lp::simplex::{DualPhase1Mode, Options, solve};
use einheit::lp::solution::Status;
use einheit::mps::parse_mps;

fn model(name: &str) -> einheit::Model {
    let file = format!("{name}.mps");
    let Some(path) = find_in_cache("meszaros/misc", &file) else {
        panic!(
            "{file} not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (the gate must not pass vacuously)"
        );
    };
    parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parses")
}

/// `cargo nextest run --run-ignored all -E 'test(the_delf_models_reach_their_optimum_on_both_phase_1_paths)'`.
#[test]
#[ignore = "cache-only instances (Mészáros misc/delf000, delf002); nightly --run-ignored all"]
fn the_delf_models_reach_their_optimum_on_both_phase_1_paths() {
    // The references: HiGHS reads the same optima to all twelve digits.
    for (name, reference) in [
        ("delf000", 3.076_298_389_112),
        ("delf002", 2.832_759_269_471),
    ] {
        let lp = model(name);
        for phase1 in [DualPhase1Mode::BoundFlip, DualPhase1Mode::CostShift] {
            let opts = Options {
                dual_phase1: phase1,
                ..Options::default()
            };
            let sol = solve(&lp, &opts);
            assert_eq!(sol.status, Status::Optimal, "{name}, {phase1:?}");
            let rel = (sol.objective - reference).abs() / reference.abs();
            assert!(
                rel <= 1e-9,
                "{name}, {phase1:?}: {} against {reference} ({rel:.1e} relative)",
                sol.objective
            );
        }
    }
    // Non-vacuity: the pass is what moved delf000's default solve.
    let sol = solve(&model("delf000"), &Options::default());
    assert!(
        sol.exact_cleanup_pivots > 0,
        "the exact cleanup never ran on delf000"
    );
}
