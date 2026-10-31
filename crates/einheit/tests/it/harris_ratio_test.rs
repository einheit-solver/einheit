//! The [`Harris`] two-pass ratio test at the `solve()` level: it and the [`Standard`]
//! exact-min-ratio oracle must reach the **same optimum** on every model (they only choose *which*
//! valid leaving row, never the optimum — correctness REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). These drive both rules
//! through the public `solve_with_ratio_test` entry point and compare objectives + feasibility,
//! including a degenerate model where many rows tie at a vertex (the case the relaxed pass is
//! designed for) and an ill-conditioned one (tiny vs huge coefficients) where the largest-pivot
//! choice keeps the basis well-conditioned. Ratio test — choosing the leaving variable each simplex iteration: how far the entering variable can move before some basic variable hits a bound., Ratio-test techniques — once simplex picks an entering variable, the ratio test picks the leaving one; the concept-level survey of how (Harris, EXPAND, bound-flipping).,
//! Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest..

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::basis::SparseLu;
use einheit::lp::pricing::Devex;
use einheit::lp::ratio_test::{Harris, Standard};
use einheit::lp::simplex::{Options, solve_with_ratio_test};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Lp, Sense};

const INF: f64 = f64::INFINITY;
const NEG_INF: f64 = f64::NEG_INFINITY;

/// Assemble an [`Lp`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes into CSC. Same
/// shape as the other solve()-level test binaries.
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
        name: "harris".into(),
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

/// Solve `lp` with the given ratio-test rule through the public seam, default [`SparseLu`] +
/// [`Devex`] (so only the ratio test varies).
fn solve_harris(lp: &Lp) -> Solution {
    solve_with_ratio_test(
        lp,
        &Options::default(),
        SparseLu::new(lp.num_rows()),
        Devex::new(),
        Harris::new(),
    )
}

fn solve_standard(lp: &Lp) -> Solution {
    solve_with_ratio_test(
        lp,
        &Options::default(),
        SparseLu::new(lp.num_rows()),
        Devex::new(),
        Standard,
    )
}

/// Both rules reach the same optimum, that optimum is `expected`, and both points are genuinely
/// feasible. The shared correctness contract for the seam.
#[track_caller]
fn assert_rules_agree(lp: &Lp, expected: f64) {
    let h = solve_harris(lp);
    let s = solve_standard(lp);
    assert_eq!(h.status, Status::Optimal, "Harris should solve to optimal");
    assert_eq!(
        s.status,
        Status::Optimal,
        "Standard should solve to optimal"
    );
    assert_close(
        h.objective,
        expected,
        OPT_TOL,
        "Harris objective vs known optimum",
    );
    assert_close(
        s.objective,
        expected,
        OPT_TOL,
        "Standard objective vs known optimum",
    );
    assert_close(
        h.objective,
        s.objective,
        OPT_TOL,
        "Harris and Standard must agree on the optimum",
    );
    assert_feasible_and_consistent(lp, &h);
    assert_feasible_and_consistent(lp, &s);
}

#[test]
fn harris_and_standard_agree_on_a_unique_vertex() {
    // max x + y  s.t.  x + 2y ≤ 14,  3x − y ≥ 0,  x − y ≤ 2 → optimum at (6, 4) = 10.
    let lp = build(
        Sense::Maximize,
        &[1.0, 1.0],
        &[(0.0, INF), (0.0, INF)],
        &[
            (vec![1.0, 2.0], NEG_INF, 14.0),
            (vec![3.0, -1.0], 0.0, INF),
            (vec![1.0, -1.0], NEG_INF, 2.0),
        ],
    );
    assert_rules_agree(&lp, 10.0);
}

#[test]
fn harris_and_standard_agree_on_a_degenerate_vertex() {
    // A primal-degenerate LP: three constraints meet at the same optimal vertex, so several rows
    // tie at a (near-)zero-length step — exactly where the relaxed pass widens the candidate set.
    // min −(x + y)  s.t.  x ≤ 1,  y ≤ 1,  x + y ≤ 2 → optimum (1, 1), objective −2.
    let lp = build(
        Sense::Minimize,
        &[-1.0, -1.0],
        &[(0.0, INF), (0.0, INF)],
        &[
            (vec![1.0, 0.0], NEG_INF, 1.0),
            (vec![0.0, 1.0], NEG_INF, 1.0),
            (vec![1.0, 1.0], NEG_INF, 2.0),
        ],
    );
    assert_rules_agree(&lp, -2.0);
}

#[test]
fn harris_and_standard_agree_with_ill_conditioned_coefficients() {
    // Wildly scaled coefficients (1e6 vs 1) put a tiny and a huge candidate pivot at the same
    // vertex — the largest-pivot choice in pass 2 keeps the basis well-conditioned. Both rules must
    // still land the same optimum. min −y  s.t.  1e6·x + y ≤ 1e6,  x ≤ 1,  y ≤ 5 → y→5, obj −5.
    let lp = build(
        Sense::Minimize,
        &[0.0, -1.0],
        &[(0.0, INF), (0.0, INF)],
        &[
            (vec![1e6, 1.0], NEG_INF, 1e6),
            (vec![1.0, 0.0], NEG_INF, 1.0),
            (vec![0.0, 1.0], NEG_INF, 5.0),
        ],
    );
    assert_rules_agree(&lp, -5.0);
}

#[test]
fn harris_and_standard_agree_on_a_boxed_lp() {
    // Boxed variables exercise the entering bound-flip cap (shared by both rules). min x − 2y
    // s.t. x + y ≤ 3, with x ∈ [0,2], y ∈ [0,2] → y→2, x→0, obj −4.
    let lp = build(
        Sense::Minimize,
        &[1.0, -2.0],
        &[(0.0, 2.0), (0.0, 2.0)],
        &[(vec![1.0, 1.0], NEG_INF, 3.0)],
    );
    assert_rules_agree(&lp, -4.0);
}
