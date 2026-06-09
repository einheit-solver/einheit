//! Shared helpers for the `lp-einheit` integration tests.
//!
//! These keep the test bodies about *correctness properties* rather than
//! plumbing: load a fixture, reconstruct a column as a `row -> value` map (so a
//! test asserts the *content* of column `j` of `A` without coupling to a
//! particular CSC ordering or to whether explicit zeros are stored), and check
//! that a returned primal point is feasible and that its objective is
//! self-consistent.
//!
//! Tolerances mirror the solver defaults (`Options::default()`, 1e-7) and the
//! task's stated 1e-6 acceptance band for hand-computed / reference optima.

#![allow(dead_code)]
// not every test binary uses every helper
// Each integration-test binary compiles its own copy of this module, so helpers
// it doesn't call look both dead and unreachably-`pub`. Both are expected for a
// shared test-helper module; silence them here rather than per item.
#![allow(unreachable_pub)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use lp_einheit::model::Lp;
use lp_einheit::solution::Solution;

/// Absolute tolerance for objective-vs-known-optimum comparisons (task spec).
pub const OPT_TOL: f64 = 1e-6;

/// Absolute tolerance for feasibility / objective-consistency checks. Slightly
/// looser than the solver's internal `feasibility_tol` (1e-7) so a solution
/// sitting exactly on a tolerance boundary does not flake the check.
pub const FEAS_TOL: f64 = 1e-6;

/// Read a fixture under `tests/fixtures/` as a string.
#[must_use]
pub fn fixture(name: &str) -> String {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests");
    path.push("fixtures");
    path.push(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
}

/// Reconstruct column `j` of the CSC matrix `A` as a `row_index -> coefficient`
/// map, summing any duplicate entries. Ordering- and zero-padding-agnostic.
#[must_use]
pub fn column(lp: &Lp, j: usize) -> BTreeMap<usize, f64> {
    let mut col = BTreeMap::new();
    for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
        *col.entry(lp.row_idx[k]).or_insert(0.0) += lp.val[k];
    }
    col
}

/// Assert that two floats agree within `tol`, with an informative message.
///
/// Equal infinities of the same sign count as equal (so `±∞` bounds compare
/// cleanly — `(-∞) - (-∞)` is `NaN`, which a naive difference test would reject).
#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    if actual == expected {
        return; // exact, incl. matching ±∞
    }
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: expected {expected}, got {actual} (|Δ| = {diff:e} > {tol:e})"
    );
}

/// Assert two floats agree to a **relative** tolerance: `|actual − expected| ≤
/// rel_tol · |expected|` (with a tiny absolute floor so values near zero don't
/// divide-by-near-zero). Use this for large-magnitude reference optima where an
/// absolute band is the wrong tool — e.g. greenbea's optimum ≈ −7.26e7 is only
/// published to three decimals, so a 1e-6 *absolute* check would spuriously fail
/// a solve that is correct to ~1e-12 *relative*.
#[track_caller]
pub fn assert_close_rel(actual: f64, expected: f64, rel_tol: f64, what: &str) {
    if actual == expected {
        return; // exact, incl. matching ±∞
    }
    let diff = (actual - expected).abs();
    // Absolute floor: `rel_tol` itself, so the bound never collapses to 0 when
    // `expected == 0`.
    let bound = rel_tol * expected.abs().max(1.0);
    assert!(
        diff <= bound,
        "{what}: expected {expected}, got {actual} \
         (|Δ| = {diff:e} > {rel_tol:e}·max(|expected|,1) = {bound:e})"
    );
}

/// Look up a variable's index by name (parser-order independent assertions).
#[must_use]
pub fn col_index(lp: &Lp, name: &str) -> usize {
    lp.col_names
        .iter()
        .position(|c| c == name)
        .unwrap_or_else(|| panic!("no column named {name:?}; have {:?}", lp.col_names))
}

/// Look up a constraint's index by name.
#[must_use]
pub fn row_index(lp: &Lp, name: &str) -> usize {
    lp.row_names
        .iter()
        .position(|r| r == name)
        .unwrap_or_else(|| panic!("no row named {name:?}; have {:?}", lp.row_names))
}

/// Recompute `row_activity = A x` for every row, from the CSC columns.
#[must_use]
pub fn row_activities(lp: &Lp, x: &[f64]) -> Vec<f64> {
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &xj) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * xj;
        }
    }
    act
}

/// Recompute the objective `cᵀx + c₀` in the model's original sense, directly
/// from the model data — the independent oracle for [`Solution::objective`].
#[must_use]
pub fn objective_of(lp: &Lp, x: &[f64]) -> f64 {
    let dot: f64 = lp.obj.iter().zip(x).map(|(c, xi)| c * xi).sum();
    dot + lp.obj_offset
}

/// Assert a returned primal point is genuinely feasible (REQ-CORRECT-02): it
/// respects every column bound and every row's `[lower, upper]` window, and the
/// reported [`Solution::objective`] matches `cᵀx + c₀` recomputed from the model
/// (REQ-CORRECT-01). Tolerant of `±∞` bounds.
#[track_caller]
pub fn assert_feasible_and_consistent(lp: &Lp, sol: &Solution) {
    assert_eq!(
        sol.x.len(),
        lp.num_cols(),
        "primal vector length must equal the number of variables"
    );

    for (j, (&xj, (&lo, &hi))) in sol
        .x
        .iter()
        .zip(lp.col_lower.iter().zip(&lp.col_upper))
        .enumerate()
    {
        assert!(xj.is_finite(), "x[{j}] is not finite: {xj}");
        assert!(xj >= lo - FEAS_TOL, "x[{j}] = {xj} below lower bound {lo}");
        assert!(xj <= hi + FEAS_TOL, "x[{j}] = {xj} above upper bound {hi}");
    }

    let act = row_activities(lp, &sol.x);
    for (i, (&a, (&lo, &hi))) in act
        .iter()
        .zip(lp.row_lower.iter().zip(&lp.row_upper))
        .enumerate()
    {
        assert!(
            a >= lo - FEAS_TOL,
            "row {i} activity {a} below row_lower {lo}"
        );
        assert!(
            a <= hi + FEAS_TOL,
            "row {i} activity {a} above row_upper {hi}"
        );
    }

    assert_close(
        sol.objective,
        objective_of(lp, &sol.x),
        FEAS_TOL,
        "reported objective vs cᵀx + c₀ recomputed from the model",
    );
}
