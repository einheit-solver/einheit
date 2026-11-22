//! The dualizer's correctness gate: a solve through the LP dual reaches the same optimum
//! as the direct solve, at a primal-feasible point, on every fixture — and the row duals a direct
//! `Optimal` solve now reports are the length of the model.
//!
//! `lp.simplex.dualize.mode = "on"` is a default-off rung-1 variant; this gate is what lets it be raced. A wrong
//! optimum here is a wrong answer, never a slower one.

use crate::common;

use common::{assert_close_rel, assert_feasible_and_consistent_rel, fixture};
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

const FIXTURES: &[&str] = &[
    "afiro.mps",
    "adlittle.mps",
    "25fv47.mps",
    "degen3.mps",
    "greenbea.mps",
];

#[test]
fn the_dualized_solve_matches_the_direct_optimum_at_a_feasible_point() {
    for name in FIXTURES {
        let lp = parse_mps(&fixture(name)).expect("fixture parses");
        let direct = solve(&lp, &Options::default());
        let via_dual = solve(
            &lp,
            &Options {
                dualize: true,
                ..Options::default()
            },
        );
        assert_eq!(direct.status, Status::Optimal, "{name}: direct");
        assert_eq!(via_dual.status, Status::Optimal, "{name}: dualized");
        assert!(via_dual.dualized, "{name}: the dualized solve must say so");
        assert!(!direct.dualized, "{name}: the direct solve must not");
        assert_close_rel(
            via_dual.objective,
            direct.objective,
            1e-6,
            &format!("{name}: objective through the dual"),
        );
        assert_eq!(
            via_dual.x.len(),
            lp.num_cols(),
            "{name}: x is in primal coordinates"
        );
        assert_feasible_and_consistent_rel(&lp, &via_dual);
        // Row duals are the solved (reduced) model's — presolve does not lift them.
        assert!(
            !via_dual.row_duals.is_empty() && via_dual.row_duals.len() <= lp.num_rows(),
            "{name}: the primal's row duals come back with the dualized solve"
        );
    }
}

#[test]
fn a_direct_optimal_solve_reports_row_duals_of_the_models_length() {
    for name in FIXTURES {
        let lp = parse_mps(&fixture(name)).expect("fixture parses");
        let sol = solve(
            &lp,
            &Options {
                presolve: einheit::lp::simplex::PresolveMode::Off,
                ..Options::default()
            },
        );
        assert_eq!(sol.status, Status::Optimal, "{name}");
        assert_eq!(sol.row_duals.len(), lp.num_rows(), "{name}: row duals");
        assert!(
            sol.row_duals.iter().all(|v| v.is_finite()),
            "{name}: finite duals"
        );
    }
}

#[test]
fn the_dualized_solve_is_correct_with_presolve_off_and_scaling_off_too() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("fixture parses");
    let direct = solve(&lp, &Options::default());
    let raw = solve(
        &lp,
        &Options {
            dualize: true,
            presolve: einheit::lp::simplex::PresolveMode::Off,
            scale: false,
            ..Options::default()
        },
    );
    assert_eq!(raw.status, Status::Optimal);
    assert_close_rel(raw.objective, direct.objective, 1e-6, "25fv47 raw dualized");
    assert_feasible_and_consistent_rel(&lp, &raw);
    assert_eq!(
        raw.row_duals.len(),
        lp.num_rows(),
        "raw: the primal's row duals, one per row"
    );
}
