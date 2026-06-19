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
use lp_einheit::solution::{Solution, Status};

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
///
/// Uses an **absolute** [`FEAS_TOL`] band on every bound/activity. This is the right
/// oracle for well-scaled LPs (the common case), but it is *too strict* on
/// large-magnitude rows: a row whose activity is `~6700` carries a residual of
/// `~κ·ε·M` through an ill-conditioned basis that can exceed `1e-6` while the point
/// is genuinely feasible (`~1e-9` *relative*). For those, use
/// [`assert_feasible_and_consistent_rel`] — the same check with the solver's own
/// **relative** bar (`feas·(1 + |scale|)`, [`crate`]'s `bound_violation_tol`, #103).
#[track_caller]
pub fn assert_feasible_and_consistent(lp: &Lp, sol: &Solution) {
    // Absolute policy: a fixed band regardless of the bound/activity magnitude.
    assert_feasible_and_consistent_with(lp, sol, |_scale| FEAS_TOL);
}

/// Like [`assert_feasible_and_consistent`] but with a **relative** feasibility band,
/// `FEAS_TOL·(1 + |scale|)`, where `scale` is the magnitude of the value and the bound
/// it is compared against — mirroring the solver's own relative certification bar
/// (`Solver::bound_violation_tol`, #103). Use this for **ill-conditioned or
/// large-magnitude** LPs (e.g. the #33 Vandermonde, row activities `~6700`), where an
/// absolute `1e-6` band would itself falsely reject a genuinely feasible point — the
/// very pitfall #33 is about. The objective consistency check stays relative to the
/// objective magnitude for the same reason.
#[track_caller]
pub fn assert_feasible_and_consistent_rel(lp: &Lp, sol: &Solution) {
    // Relative policy: the band scales with the magnitude of what is being compared,
    // so a large-magnitude row is judged on its *relative* residual.
    assert_feasible_and_consistent_with(lp, sol, |scale| FEAS_TOL * (1.0 + scale));
}

/// Shared core of the feasibility/consistency oracle, parameterised by a per-element
/// tolerance `band(scale) -> tol` where `scale` is the magnitude of the value and the
/// bound being compared. The absolute and relative public variants differ only in
/// `band`. `±∞` bounds are skipped (never violated, and would make a relative band
/// infinite).
#[track_caller]
fn assert_feasible_and_consistent_with(lp: &Lp, sol: &Solution, band: impl Fn(f64) -> f64) {
    assert_eq!(
        sol.x.len(),
        lp.num_cols(),
        "primal vector length must equal the number of variables"
    );

    // Finite magnitude, so an `±∞` bound contributes 0 to the scale instead of `inf`.
    let finite = |x: f64| if x.is_finite() { x.abs() } else { 0.0 };

    for (j, (&xj, (&lo, &hi))) in sol
        .x
        .iter()
        .zip(lp.col_lower.iter().zip(&lp.col_upper))
        .enumerate()
    {
        assert!(xj.is_finite(), "x[{j}] is not finite: {xj}");
        let tol = band(finite(xj).max(finite(lo)).max(finite(hi)));
        assert!(
            xj >= lo - tol,
            "x[{j}] = {xj} below lower bound {lo} (tol {tol:e})"
        );
        assert!(
            xj <= hi + tol,
            "x[{j}] = {xj} above upper bound {hi} (tol {tol:e})"
        );
    }

    let act = row_activities(lp, &sol.x);
    for (i, (&a, (&lo, &hi))) in act
        .iter()
        .zip(lp.row_lower.iter().zip(&lp.row_upper))
        .enumerate()
    {
        let tol = band(finite(a).max(finite(lo)).max(finite(hi)));
        assert!(
            a >= lo - tol,
            "row {i} activity {a} below row_lower {lo} (tol {tol:e})"
        );
        assert!(
            a <= hi + tol,
            "row {i} activity {a} above row_upper {hi} (tol {tol:e})"
        );
    }

    // Objective consistency, relative to the objective magnitude (the same reasoning:
    // a large objective carries a proportionally larger round-off).
    assert_close(
        sol.objective,
        objective_of(lp, &sol.x),
        band(sol.objective.abs()),
        "reported objective vs cᵀx + c₀ recomputed from the model",
    );
}

/// Which feasibility band [`assert_same_optimum`] judges the returned point on: an
/// absolute `FEAS_TOL` for well-scaled instances, or a magnitude-relative band for the
/// large / ill-conditioned ones (a flat `1e-6` would falsely reject a genuinely feasible
/// point whose row activities run to `~1e4`). Selects between
/// [`assert_feasible_and_consistent`] and [`assert_feasible_and_consistent_rel`].
#[derive(Clone, Copy)]
pub enum FeasBand {
    Absolute,
    Relative,
}

/// **The same-optimum correctness oracle** — the shared gate for any lever that may change
/// the *answer path* but must never change the *answer*, i.e. a **non-bit-identical** flip
/// (it reorders pivots / reassociates floating-point, so the #482 exact-`==` reachable-set
/// gate does not apply). The guarantee is the [[methodology]] "Correctness oracle"
/// (REQ-CORRECT-01/05): the reported optimum is a property of the *instance*, not the run —
/// so the lever may change iteration count, search path, even *which* optimal vertex is
/// returned, but `challenger` must reach the **same objective** as the `oracle` (the
/// lever-off carry) within [`OPT_TOL`], and both points must be feasible + objective-consistent
/// in the original variable space.
///
/// Decoupled from *how* each arm is produced: the caller passes the two already-computed
/// [`Solution`]s (the routing-flip consumer toggles a basis flag and runs `solve_with`; the
/// presolve-rule consumer round-trips through `presolve → solve(reduced) → postsolve`), and
/// this asserts only the observable outcome. Never asserts exact `==`, the iteration count,
/// or a specific vertex (REQ-CORRECT-05 — the lever legitimately changes all three).
///
/// `oracle` is the lever-OFF carry (the trusted answer); `challenger` is the lever-ON arm.
#[track_caller]
pub fn assert_same_optimum(
    name: &str,
    lp: &Lp,
    oracle: &Solution,
    challenger: &Solution,
    band: FeasBand,
) {
    assert_eq!(
        oracle.status,
        Status::Optimal,
        "{name}: oracle (lever OFF, the carry) must solve Optimal — it is the trusted answer",
    );
    assert_eq!(
        challenger.status,
        Status::Optimal,
        "{name}: challenger (lever ON) must also solve Optimal, not {:?}",
        challenger.status,
    );
    // Same optimum — the lever is invisible to the answer (objective is a property of the
    // instance, not the run).
    assert_close(
        challenger.objective,
        oracle.objective,
        OPT_TOL,
        &format!("{name}: challenger (lever ON) objective vs the oracle (lever OFF) optimum"),
    );
    // Both points feasible + objective-consistent in the original space (the challenger may
    // land a different optimal vertex — REQ-CORRECT-05 — but it must be a real one).
    match band {
        FeasBand::Absolute => {
            assert_feasible_and_consistent(lp, oracle);
            assert_feasible_and_consistent(lp, challenger);
        }
        FeasBand::Relative => {
            assert_feasible_and_consistent_rel(lp, oracle);
            assert_feasible_and_consistent_rel(lp, challenger);
        }
    }
}
