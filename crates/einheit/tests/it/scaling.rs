//! End-to-end **scaling** behaviour via the opt-in `solve_with_scaler` (`crate::scaling`,
//! part 2). Scaling is **off by default** (`solve` does not scale); these tests drive it explicitly.
//!
//! They assert that geometric-mean scaling (a) is correct — a scaled solve reaches the same
//! hand-known optimum and returns a primal point feasible in the *original* coordinates after
//! unscaling — and (b) actually engages on badly-scaled input while staying out of the way on
//! well-scaled input. Correctness only, never the pivot path (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.));
//! Scaling — multiplies each row and column of the constraint matrix by a positive factor before solving, to improve numerical conditioning., Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest..

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, row_activities};
use einheit::lp::scaling::{GeometricMean, Scaler};
use einheit::lp::simplex::{Options, solve_with_scaler};
use einheit::lp::solution::Status;
use einheit::model::{Lp, Sense};

const INF: f64 = f64::INFINITY;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Lp`. Shared shape with the other
/// solve()-level test binaries.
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
        name: "scaling".into(),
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

/// A badly-scaled LP — coefficients spanning `1e8` across rows — solved with `solve_with_scaler`
/// (the opt-in scaling path) must reach its hand-computed optimum, and the **unscaled** primal point
/// it returns must be feasible in the *original* coordinates.
///
/// `min x + y` s.t. `1e8·x + 1e8·y ≥ 1e8` (row 0), `1e-4·x + 1·y ≤ 10` (row 1), `0 ≤ x,y ≤ 5`.
/// Row 0 forces `x + y ≥ 1`; minimizing `x + y` makes it tight, optimum `1` (e.g. at `x=1, y=0`).
#[test]
fn badly_scaled_lp_reaches_optimum_and_returns_feasible_unscaled_point() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, 5.0), (0.0, 5.0)],
        &[
            (vec![1e8, 1e8], 1e8, INF), // x + y >= 1, written ill-scaled
            (vec![1e-4, 1.0], 0.0, 10.0),
        ],
    );
    // Ungated: this test exercises the scale→unscale round-trip, so it must drive scaling
    // deterministically regardless of the residual gate's fire/decline decision.
    let sol = solve_with_scaler(&lp, &Options::default(), &GeometricMean::ungated());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 1.0, OPT_TOL, "x + y >= 1, min x + y => 1");
    // The returned primal is in ORIGINAL variable coordinates (unscaled): it must satisfy the
    // original bounds and rows. The activity on the 1e8 row is checked relative to its magnitude.
    assert_feasible_and_consistent(&lp, &sol);
    let act = row_activities(&lp, &sol.x);
    let rel0 = (act[0] - 1e8).abs() / (1.0 + 1e8); // row 0 lower bound is 1e8
    assert!(
        act[0] >= 1e8 - 1e-6 * (1.0 + 1e8),
        "row 0 must meet its >= 1e8 bound (rel {rel0:e})"
    );
}

/// The `GeometricMean` scaler **engages** on a badly-scaled matrix (returns non-identity factors,
/// all exact powers of two) and **declines** on an already-balanced one (the no-scale band). Uses
/// the ungated scaler to isolate the engage-vs-band behavior from the residual gate (covered by
/// the `scaling` unit tests).
#[test]
fn geometric_mean_scaler_engages_only_when_it_helps() {
    let badly_scaled = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF), (0.0, INF)],
        &[(vec![1e6, 1e-3], 1.0, INF)],
    );
    let s = GeometricMean::ungated().compute(&badly_scaled);
    assert!(!s.is_identity(), "1e9-spread matrix must be scaled");
    for f in s.row.iter().chain(&s.col) {
        assert_eq!(
            f.log2().fract(),
            0.0,
            "scale factor {f} must be a power of two"
        );
    }

    let balanced = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF), (0.0, INF)],
        &[(vec![1.0, 2.0], 1.0, INF)],
    );
    assert!(
        GeometricMean::ungated().compute(&balanced).is_identity(),
        "a balanced matrix must be left unscaled (no-scale band)"
    );
}
