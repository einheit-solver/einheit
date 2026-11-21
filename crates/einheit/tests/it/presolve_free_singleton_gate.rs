//! **The implied-free column singleton in an inequality row** (`DefaultPresolve::free_singleton`,
//! `lp.simplex.presolve.free_singleton = "on" | "off"`). A singleton column with a cost whose box the row implies
//! has an equation for its dual constraint, `y_r = c / a`, so the row's dual sign is known and the
//! row binds at the side that sign picks; it becomes an equality there and the column is
//! eliminated with no fill. The gate pins the four cases the rule must tell apart:
//!
//! * `c / a < 0` binds the **upper** side; `c / a > 0` the **lower** side — same optimum as the
//!   raw model, and the reduction is a `Substituted` step (non-vacuity: `free_singletons = 1`,
//!   the carry leaves the column).
//! * the chosen side infinite — the objective is unbounded along the column — is **left to the
//!   solver** (`free_singletons = 0`, the solve reports `Unbounded`).
//! * a box the row does **not** imply is refused.

use einheit::lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;
const OPT_TOL: f64 = 1e-6;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Model`.
fn build(obj: &[f64], col_bounds: &[(f64, f64)], rows: &[(Vec<f64>, f64, f64)]) -> Model {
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
        name: "free-singleton-gate".into(),
        sense: Sense::Minimize,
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

/// ```text
/// r0: 2 ≤ x + y + s ≤ 10     x, y [0, 4]   s [−6, 10] (implied: 2 − 8 ≤ s ≤ 10 − 0)
/// r1: x + y + t ≤ 20         t [0, 20], cost 0 (keeps x and y off the singleton rules)
/// min x + y + c_s·s
/// ```
fn ranged_lp(c_s: f64) -> Model {
    //           x    y    s    t
    build(
        &[1.0, 1.0, c_s, 0.0],
        &[(0.0, 4.0), (0.0, 4.0), (-6.0, 10.0), (0.0, 20.0)],
        &[
            (vec![1.0, 1.0, 1.0, 0.0], 2.0, 10.0),
            (vec![1.0, 1.0, 0.0, 1.0], -INF, 20.0),
        ],
    )
}

fn raw_optimum(lp: &Model) -> (Status, f64) {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(lp, &opts);
    (sol.status, sol.objective)
}

/// Presolve with the rule `on`/`off`, solve what is left, return (status, objective, fired).
fn via(lp: &Model, on: bool) -> (Status, f64, u32) {
    // the rule in isolation: the pre-flip carry (layer off, pin off) plus the rule
    let p = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dual_pin(false)
        .free_singleton(on);
    let res = p.presolve(lp);
    let fired = res.free_singletons;
    match res.status {
        PresolveStatus::Reduced => {
            let opts = Options {
                presolve: PresolveMode::Off,
                ..Options::default()
            };
            let sol = solve(&res.model, &opts);
            (sol.status, sol.objective, fired)
        }
        PresolveStatus::Infeasible => (Status::Infeasible, f64::NAN, fired),
    }
}

#[test]
fn a_negative_reduced_cost_binds_the_upper_side() {
    // c/a = −1 < 0: the row binds at 10, s = 10 − x − y, min 2x + 2y − 10 = −10.
    let lp = ranged_lp(-1.0);
    let (st, raw) = raw_optimum(&lp);
    assert_eq!(st, Status::Optimal);
    assert!((raw + 10.0).abs() < OPT_TOL, "raw optimum {raw}");
    let (_, off, off_fired) = via(&lp, false);
    let (_, on, on_fired) = via(&lp, true);
    assert_eq!(off_fired, 0, "the carry leaves the singleton");
    assert_eq!(on_fired, 1, "the rule substitutes s (non-vacuity)");
    assert!((off + 10.0).abs() < OPT_TOL, "off optimum {off}");
    assert!((on + 10.0).abs() < OPT_TOL, "on optimum {on}");
}

#[test]
fn a_positive_reduced_cost_binds_the_lower_side() {
    // c/a = +1 > 0: the row binds at 2, s = 2 − x − y, the objective is the constant 2.
    let lp = ranged_lp(1.0);
    let (st, raw) = raw_optimum(&lp);
    assert_eq!(st, Status::Optimal);
    assert!((raw - 2.0).abs() < OPT_TOL, "raw optimum {raw}");
    let (_, on, on_fired) = via(&lp, true);
    assert_eq!(on_fired, 1);
    assert!((on - 2.0).abs() < OPT_TOL, "on optimum {on}");
}

#[test]
fn an_infinite_binding_side_is_left_to_the_solver() {
    // r0: x + y + s ≤ 10 with s (−∞, 10] (both sides implied) and cost +1: c/a > 0 wants the
    // lower side, which is −∞ — the model is unbounded along s, and the rule must not fire.
    let lp = build(
        &[1.0, 1.0, 1.0, 0.0],
        &[(0.0, 4.0), (0.0, 4.0), (-INF, 10.0), (0.0, 20.0)],
        &[
            (vec![1.0, 1.0, 1.0, 0.0], -INF, 10.0),
            (vec![1.0, 1.0, 0.0, 1.0], -INF, 20.0),
        ],
    );
    let (st, _) = raw_optimum(&lp);
    assert_eq!(st, Status::Unbounded, "the raw model is unbounded along s");
    let (st_on, _, fired) = via(&lp, true);
    assert_eq!(fired, 0, "no finite side to bind: the rule stays out");
    assert_eq!(st_on, Status::Unbounded);
}

#[test]
fn a_box_the_row_does_not_imply_is_refused() {
    // s [0, 10] on a `≤`-only row: the lower side is not implied (nothing bounds x + y + s
    // below), so s is not implied free and keeps its box; optimum 0 (s at its own lower bound).
    let lp = build(
        &[1.0, 1.0, 1.0, 0.0],
        &[(0.0, 4.0), (0.0, 4.0), (0.0, 10.0), (0.0, 20.0)],
        &[
            (vec![1.0, 1.0, 1.0, 0.0], -INF, 10.0),
            (vec![1.0, 1.0, 0.0, 1.0], -INF, 20.0),
        ],
    );
    let (st, raw) = raw_optimum(&lp);
    assert_eq!(st, Status::Optimal);
    assert!(raw.abs() < OPT_TOL);
    let (_, on, fired) = via(&lp, true);
    assert_eq!(fired, 0, "an explicit bound the row does not imply is kept");
    assert!(on.abs() < OPT_TOL, "on optimum {on}");
}
