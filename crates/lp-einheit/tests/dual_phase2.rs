//! Math's own correctness probe for the **dual phase-2 spine** (#137).
//!
//! Distinct from the tester's staged `dual_driver_gate.rs` (the observable #131 gate, which flips
//! its `#[ignore]`s as each sub-issue lands): this binary is the spine's *self-test* — small
//! dual-feasible LPs solved through `Options { driver: Driver::Dual, .. }`, cross-checked against the
//! primal oracle and the known optimum, so the loop PR is green on its own. It exercises every status
//! branch the spine owns (Optimal off the slack basis, boxed variables, and the dual-unbounded ⇒
//! primal-infeasible path), with a dual-feasible start (the spine assumes one; dual phase 1 is a
//! later sub-issue). See `wiki/architecture/lp-einheit/dual-driver-design.md`.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use lp_einheit::model::{Lp, Sense};
use lp_einheit::simplex::{Driver, Options, solve};
use lp_einheit::solution::Status;

const INF: f64 = f64::INFINITY;
const NINF: f64 = f64::NEG_INFINITY;

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC). Same shape as
/// the dual-gate fixtures so the two stay in step.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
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
    Lp {
        name: "dual-phase2".into(),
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
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// Solve `lp` with the dual driver via the canonical selector.
fn dual(lp: &Lp) -> lp_einheit::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            ..Options::default()
        },
    )
}

/// **Spine, trivial case.** A `min` with non-negative costs and `≤` rows is already optimal at the
/// slack basis (primal- and dual-feasible), so the dual must return `Optimal` at the origin in **zero
/// pivots** — the loop's terminate-immediately branch.
#[test]
fn dual_solves_already_optimal_slack_basis_in_zero_pivots() {
    let lp = build(
        Sense::Minimize,
        &[3.0, 2.0, 4.0],
        &[(0.0, INF); 3],
        &[
            (vec![1.0, 1.0, 1.0], NINF, 5.0),
            (vec![2.0, 0.0, 1.0], NINF, 4.0),
        ],
    );
    let sol = dual(&lp);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "trivial dual case must be Optimal"
    );
    assert_close(sol.objective, 0.0, OPT_TOL, "origin optimum");
    assert_eq!(sol.iters, 0, "already-optimal slack basis ⇒ no dual pivot");
    assert_feasible_and_consistent(&lp, &sol);
}

/// **Spine, off the slack basis.** `min x0 + x1` s.t. `x0 + x1 ≥ 3` (encoded `−x0 − x1 ≤ −3`, which
/// keeps the slack-basis reduced costs `≥ 0` — dual-feasible). The slack basis is *primal-infeasible*
/// (the slack is below its lower bound), so the dual must pivot at least once and reach the known
/// optimum `3`, matching the primal.
#[test]
fn dual_moves_off_the_slack_basis_to_the_known_optimum() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF); 2],
        &[(vec![-1.0, -1.0], NINF, -3.0)],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Optimal, "dual must reach Optimal");
    assert_close(d.objective, 3.0, OPT_TOL, "dual optimum vs known");
    assert_close(
        d.objective,
        p.objective,
        OPT_TOL,
        "dual vs primal cross-check",
    );
    assert!(
        d.iters >= 1,
        "must take at least one dual pivot off the slack basis"
    );
    assert_feasible_and_consistent(&lp, &d);
}

/// **Spine, multi-pivot.** Two `≥` rows with non-negative costs — dual-feasible at the slack basis,
/// primal-infeasible, needs more than one dual pivot. `min 2x0 + 3x1 + x2` s.t. `x0+x1+x2 ≥ 4`,
/// `x1+2x2 ≥ 3`, `x ≥ 0`. Cross-check value + feasibility against the primal oracle.
#[test]
fn dual_solves_a_multi_pivot_instance_matching_primal() {
    let lp = build(
        Sense::Minimize,
        &[2.0, 3.0, 1.0],
        &[(0.0, INF); 3],
        &[
            (vec![-1.0, -1.0, -1.0], NINF, -4.0),
            (vec![0.0, -1.0, -2.0], NINF, -3.0),
        ],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Optimal);
    assert_close(d.objective, p.objective, OPT_TOL, "dual vs primal");
    assert_feasible_and_consistent(&lp, &d);
}

/// **Spine, boxed variables.** Same shape, structural columns boxed `[0, 3]`, so dual pivots cross
/// finite upper bounds (the leaving variable can snap to an upper bound, exercising the `s = −1`
/// sign branch of the dual ratio test). Must still agree with the primal.
#[test]
fn dual_solves_a_boxed_instance_matching_primal() {
    let lp = build(
        Sense::Minimize,
        &[2.0, 3.0, 1.0],
        &[(0.0, 3.0); 3],
        &[
            (vec![-1.0, -1.0, -1.0], NINF, -4.0),
            (vec![0.0, -1.0, -2.0], NINF, -3.0),
        ],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, p.status, "dual status must match primal");
    assert_close(d.objective, p.objective, OPT_TOL, "dual vs primal (boxed)");
    assert_feasible_and_consistent(&lp, &d);
}

/// **Spine, infeasibility.** An empty polytope reached from a dual-feasible start: `x0+x1 ≥ 5` AND
/// `x0+x1 ≤ 2` contradict. The dual ratio test finds no eligible entering column (the dual is
/// unbounded), so the spine must return `Infeasible` — the same status the primal reaches.
#[test]
fn dual_detects_primal_infeasible_via_an_unbounded_dual_step() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF); 2],
        &[(vec![-1.0, -1.0], NINF, -5.0), (vec![1.0, 1.0], NINF, 2.0)],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Infeasible, "dual must report Infeasible");
    assert_eq!(d.status, p.status, "dual infeasibility must match primal");
}
