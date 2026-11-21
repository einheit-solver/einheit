//! Status-correctness tests for [`einheit::lp::simplex::solve`] (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)).
//!
//! `Infeasible` and `Unbounded` are *proofs* about the instance and must be
//! reported distinctly from "no answer within limits" (`IterationLimit`). These
//! are correctness properties of the instance, not of the run (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)),
//! so each case is constructed so the status is unambiguous.

use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;

/// Build a single-row LP `lo ≤ coeffs·x ≤ hi` with the given sense, objective,
/// and per-column bounds (defaults `[0, +∞]`). Multiple rows via `extra_rows`.
fn lp_with(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Model {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Model {
        name: "status".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// Contradictory constraints: x ≥ 2 and x ≤ 1 with x ≥ 0. No feasible point.
/// Must be proven `Infeasible` (not iteration limit, not a bogus optimum).
#[test]
fn contradictory_constraints_are_infeasible() {
    let lp = lp_with(
        Sense::Minimize,
        &[1.0],
        &[(0.0, INF)],
        &[
            (vec![1.0], 2.0, INF),  // x >= 2
            (vec![1.0], -INF, 1.0), // x <= 1
        ],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "x>=2 and x<=1 has no feasible point"
    );
}

/// Two-variable infeasible system: x + y ≤ 1 and x + y ≥ 3, both nonnegative.
#[test]
fn disjoint_halfspaces_are_infeasible() {
    let lp = lp_with(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF), (0.0, INF)],
        &[
            (vec![1.0, 1.0], -INF, 1.0), // x + y <= 1
            (vec![1.0, 1.0], 3.0, INF),  // x + y >= 3
        ],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Infeasible);
}

/// min -x with x ≥ 0 and no upper bound: objective → −∞. Must be `Unbounded`.
#[test]
fn minimize_downhill_is_unbounded() {
    let lp = lp_with(Sense::Minimize, &[-1.0], &[(0.0, INF)], &[]);
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Unbounded,
        "min -x with x unbounded above is unbounded"
    );
}

/// max x with x ≥ 0 and a non-binding constraint: objective → +∞. `Unbounded`.
/// (The constraint x ≥ 1 leaves x free above, so the maximize direction is open.)
#[test]
fn maximize_uphill_is_unbounded() {
    let lp = lp_with(
        Sense::Maximize,
        &[1.0],
        &[(0.0, INF)],
        &[(vec![1.0], 1.0, INF)], // x >= 1, no upper limit
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Unbounded,
        "max x with x unbounded above"
    );
}

/// A feasible, bounded LP must NOT be reported as infeasible or unbounded — the
/// negative control that keeps the status detectors honest.
#[test]
fn bounded_feasible_is_optimal_not_a_false_proof() {
    let lp = lp_with(
        Sense::Maximize,
        &[1.0],
        &[(0.0, 10.0)],            // x in [0, 10]
        &[(vec![1.0], -INF, 4.0)], // x <= 4
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "a bounded feasible LP is Optimal, never a false infeasible/unbounded proof"
    );
}

/// Time-limit guard rail: a solve whose wall-clock `time_limit` is already exhausted must exit with
/// `IterationLimit` (the "resource cap hit, no answer" status) at the first loop top — never a
/// false Optimal/Infeasible, never a grind. An f64::MIN_POSITIVE deadline has provably passed by
/// the time the loop first checks it, so this is deterministic without sleeping.
#[test]
fn exhausted_time_limit_exits_iteration_limit() {
    let lp = lp_with(
        Sense::Maximize,
        &[1.0],
        &[(0.0, 10.0)],            // x in [0, 10]
        &[(vec![1.0], -INF, 4.0)], // x <= 4 — feasible and bounded; only the cap stops it
    );
    let sol = solve(
        &lp,
        &Options {
            time_limit: Some(f64::MIN_POSITIVE),
            // ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator)): the default is now presolve-ON, which solves this trivial
            // single-variable LP structurally (no simplex, no cap ever bites → Optimal). This test
            // exercises the SIMPLEX resource-cap exit, so pin presolve OFF to force the simplex path.
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(
        sol.status,
        Status::IterationLimit,
        "an exhausted time limit is a resource-cap exit, not a false status"
    );
}

/// The negative control for the time limit: a generous deadline must not perturb the solve —
/// same Optimal status as the uncapped run (the limit only ever *stops* work, never changes it).
#[test]
fn generous_time_limit_does_not_change_the_answer() {
    let lp = lp_with(
        Sense::Maximize,
        &[1.0],
        &[(0.0, 10.0)],
        &[(vec![1.0], -INF, 4.0)],
    );
    let sol = solve(
        &lp,
        &Options {
            time_limit: Some(3600.0),
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective - 4.0).abs() < 1e-9, "optimum is x = 4");
}
