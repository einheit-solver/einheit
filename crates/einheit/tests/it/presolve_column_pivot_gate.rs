//! **The substitution pivot clears the stability bar on its row or on its column — correctness
//! gate.** An equality substitution pivots on a free (or implied-free) column's entry `a_p`. The
//! bar is `|a_p| ≥ 0.01 · max|row|` **or** `|a_p| ≥ 0.01 · max|column|`, the same either-line rule
//! HiGHS's presolve applies. A row-only bar refused the staircase free-column pivots whose entry
//! is small beside the row's large coefficients but the largest in its own column.
//!
//! * **Non-vacuity** — the fixture's pivot is below the bar on its row (`0.5 < 0.01 · 100`) and
//!   above it on its column, so only the column half admits it: the equality row is gone after
//!   presolve.
//! * **Refusal** — the same row with a column entry 1,000× the pivot keeps the row: small on both
//!   lines, the pivot is refused.
//! * **Same optimum** — both reduced models reach the optimum the unreduced model reaches.

use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;
const OPT_TOL: f64 = 1e-7;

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
        name: "column-pivot-gate".into(),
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

/// Columns `y, z` boxed in `[0, 1]`, `f` free, `u, v` in `[0, 10]`. Row 0 is the equality
/// `100·y + 60·z + 0.5·f = 50`; `f` also sits in rows 1 and 2 with coefficients `1` and
/// `big_f` (the column's largest entry). Optimum is reached with `f` interior, so it is a genuine
/// free column the substitution eliminates.
fn staircase(big_f: f64) -> Model {
    build(
        &[1.0, 2.0, 0.0, 1.0, 1.0],
        &[
            (0.0, 1.0),
            (0.0, 1.0),
            (-INF, INF),
            (0.0, 10.0),
            (0.0, 10.0),
        ],
        &[
            (vec![100.0, 60.0, 0.5, 0.0, 0.0], 50.0, 50.0), // the equality to substitute
            (vec![0.0, 0.0, 1.0, 1.0, 0.0], 2.0, INF),      // f + u ≥ 2
            (vec![0.0, 0.0, big_f, 0.0, 1.0], -3.0, INF),   // big_f·f + v ≥ −3
            (vec![1.0, 1.0, 0.0, 1.0, 1.0], 0.2, INF),      // y + z + u + v ≥ 0.2
        ],
    )
}

fn reduced_rows_and_optimum(lp: &Model) -> (usize, f64) {
    let res = DefaultPresolve::shipped().presolve(lp);
    assert_eq!(
        res.status,
        PresolveStatus::Reduced,
        "the fixture must reduce, not conclude"
    );
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&res.model, &opts);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "the reduced model must solve to Optimal"
    );
    (res.model.num_rows(), sol.objective)
}

fn direct_optimum(lp: &Model) -> f64 {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(lp, &opts);
    assert_eq!(sol.status, Status::Optimal);
    sol.objective
}

#[test]
fn a_pivot_small_on_its_row_but_not_its_column_is_substituted() {
    let lp = staircase(1.0);
    let (rows, opt) = reduced_rows_and_optimum(&lp);
    let want = direct_optimum(&lp);
    assert!(
        rows < 4,
        "the column half of the bar must admit f's pivot (0.5 < 0.01·100 on the row, 0.5 ≥ \
         0.01·1 on the column): rows after presolve {rows}"
    );
    assert!(
        (opt - want).abs() <= OPT_TOL * (1.0 + want.abs()),
        "optimum {opt} != {want}"
    );
}

#[test]
fn a_pivot_small_on_both_lines_is_refused() {
    let lp = staircase(1000.0);
    let (rows, opt) = reduced_rows_and_optimum(&lp);
    let want = direct_optimum(&lp);
    let (rows_admitted, _) = reduced_rows_and_optimum(&staircase(1.0));
    assert!(
        rows > rows_admitted,
        "a column entry 1000x the pivot must refuse it on both lines: rows {rows} vs the \
         admitted fixture's {rows_admitted}"
    );
    assert!(
        (opt - want).abs() <= OPT_TOL * (1.0 + want.abs()),
        "optimum {opt} != {want}"
    );
}
