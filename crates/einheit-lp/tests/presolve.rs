//! Reversible-presolve tests for [`einheit_lp::presolve`].
//!
//! Presolve is correct iff **solving the reduced model and postsolving** lands a
//! point that is feasible and objective-consistent **against the original model**
//! and reaches the original's optimum (`Presolve — Transformations applied before search to shrink and tighten the model; often the single biggest lever on wall time.`: "Presolve must
//! be reversible … must preserve correctness"). Every test therefore checks the
//! postsolved point against the *untouched* input, never against the reduced one —
//! the reduction is invisible to the answer.
//!
//! Layers, mirroring `solve_known_optima.rs`:
//!
//! * **Identity oracle** — [`IdentityPresolve`] then solve+postsolve must equal a
//!   plain solve (the reducing strategy's correctness is judged against this).
//! * **Hand-built reductions** — tiny LPs exercising fixed columns, singleton
//!   rows, empty rows, and bound tightening; the postsolved optimum is hand-known.
//! * **Netlib regression** — afiro / adlittle / 25fv47 still reach their published
//!   optima through presolve+postsolve, and the reduced model is no larger.
//! * **Infeasibility** — presolve *proves* infeasible on a forced contradiction.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit_lp::model::{Lp, Sense};
use einheit_lp::mps::parse_mps;
use einheit_lp::presolve::{
    DefaultPresolve, IdentityPresolve, PresolveStatus, Presolver, Reductions,
};
use einheit_lp::simplex::{Options, solve};
use einheit_lp::solution::{Solution, Status};

const INF: f64 = f64::INFINITY;

/// Dense-input [`Lp`] builder (same shape as `solve_known_optima.rs`'s) so the
/// reduction cases read as LP math, not CSC plumbing.
struct Builder {
    sense: Sense,
    obj: Vec<f64>,
    obj_offset: f64,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    rows: Vec<(Vec<f64>, f64, f64)>,
}

impl Builder {
    fn new(sense: Sense, obj: &[f64]) -> Self {
        let n = obj.len();
        Self {
            sense,
            obj: obj.to_vec(),
            obj_offset: 0.0,
            col_lower: vec![0.0; n],
            col_upper: vec![INF; n],
            rows: Vec::new(),
        }
    }

    fn col_bounds(mut self, j: usize, lo: f64, hi: f64) -> Self {
        self.col_lower[j] = lo;
        self.col_upper[j] = hi;
        self
    }

    fn row(mut self, coeffs: &[f64], lo: f64, hi: f64) -> Self {
        assert_eq!(coeffs.len(), self.obj.len(), "row width mismatch");
        self.rows.push((coeffs.to_vec(), lo, hi));
        self
    }

    fn build(self) -> Lp {
        let n = self.obj.len();
        let m = self.rows.len();
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut val = Vec::new();
        for j in 0..n {
            for (i, (coeffs, _, _)) in self.rows.iter().enumerate() {
                if coeffs[j] != 0.0 {
                    row_idx.push(i);
                    val.push(coeffs[j]);
                }
            }
            col_ptr[j + 1] = row_idx.len();
        }
        let row_lower = self.rows.iter().map(|r| r.1).collect();
        let row_upper = self.rows.iter().map(|r| r.2).collect();
        Lp {
            name: "presolve-test".into(),
            sense: self.sense,
            obj: self.obj,
            obj_offset: self.obj_offset,
            col_ptr,
            row_idx,
            val,
            col_lower: self.col_lower,
            col_upper: self.col_upper,
            row_lower,
            row_upper,
            col_type: Vec::new(),
            col_names: (0..n).map(|j| format!("x{j}")).collect(),
            row_names: (0..m).map(|i| format!("c{i}")).collect(),
        }
    }
}

/// Presolve with `DefaultPresolve`, solve the reduced model, postsolve back to the
/// original space, and rebuild a [`Solution`] *in the original variable space*.
/// The reduced objective already carries the original optimum (fixed columns'
/// contribution is folded into the reduced `obj_offset`), so the value passes
/// through unchanged. Panics if presolve declared infeasibility — callers that
/// expect that use [`presolve_status`] instead.
fn solve_via_presolve(lp: &Lp) -> Solution {
    solve_via(lp, DefaultPresolve::default())
}

/// Same as [`solve_via_presolve`] but with the opt-in aggregator / free-column
/// substitution enabled — used by the longer-equality-row cases.
fn solve_via_presolve_agg(lp: &Lp) -> Solution {
    solve_via(lp, DefaultPresolve::with_aggregator())
}

fn solve_via<P: Presolver>(lp: &Lp, presolver: P) -> Solution {
    let res = presolver.presolve(lp);
    assert_eq!(
        res.status,
        PresolveStatus::Reduced,
        "expected a reducible model, not a presolve-proven infeasibility",
    );
    let reduced = solve(&res.model, &Options::default());
    let x = res.reductions.postsolve(&reduced.x);
    // Only `x` is lifted to original coordinates; carry every other field through (struct-update
    // keeps this robust to new diagnostic fields like dse_weights / basic_vars).
    Solution { x, ..reduced }
}

/// Just the presolve verdict, for the infeasibility-detection cases.
fn presolve_status(lp: &Lp) -> PresolveStatus {
    DefaultPresolve::default().presolve(lp).status
}

/// Presolve verdict with the aggregator enabled (longer-row cases).
fn presolve_status_agg(lp: &Lp) -> PresolveStatus {
    DefaultPresolve::with_aggregator().presolve(lp).status
}

// --- Identity oracle: presolve must be a no-op-equivalent under IdentityPresolve.

/// `IdentityPresolve` returns the model untouched and an identity log; solving it
/// and postsolving must reproduce a plain solve exactly (same width, same value).
#[test]
fn identity_presolve_matches_plain_solve() {
    let lp = Builder::new(Sense::Maximize, &[3.0, 2.0])
        .row(&[1.0, 1.0], -INF, 4.0)
        .row(&[1.0, 3.0], -INF, 6.0)
        .build();

    let plain = solve(&lp, &Options::default());

    let res = IdentityPresolve.presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.model.num_cols(), lp.num_cols(), "identity keeps n");
    assert_eq!(res.model.num_rows(), lp.num_rows(), "identity keeps m");
    let reduced = solve(&res.model, &Options::default());
    let x = res.reductions.postsolve(&reduced.x);

    assert_eq!(reduced.status, plain.status);
    assert_close(
        reduced.objective,
        plain.objective,
        OPT_TOL,
        "identity value",
    );
    assert_eq!(x.len(), lp.num_cols(), "postsolve restores full width");
}

// --- Hand-built reductions: each lands the known optimum after postsolve. ---

/// A fixed column (lower == upper) is removed and its value restored by postsolve.
/// min x + y  s.t.  x + y = 5,  x == 2 (fixed), y ≥ 0  ->  y = 3, value 5.
#[test]
fn fixed_column_removed_and_restored() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .col_bounds(0, 2.0, 2.0) // x fixed at 2
        .row(&[1.0, 1.0], 5.0, 5.0)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_cols() < lp.num_cols(),
        "the fixed column must be removed: {} -> {}",
        lp.num_cols(),
        res.model.num_cols(),
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 5.0, OPT_TOL, "min x+y, x fixed at 2, x+y=5");
    assert_close(sol.x[0], 2.0, OPT_TOL, "postsolve restores the fixed x");
    assert_feasible_and_consistent(&lp, &sol); // checks against the ORIGINAL model
}

/// A singleton row becomes a column bound, then the row is dropped.
/// min -y  s.t.  x + y ≤ 10,  2 ≤ y (singleton row),  0 ≤ x ≤ 1.
/// Maximize y: x at its lower 0 gives y ≤ 10; y in [2, 10] -> y = 10, value -10.
#[test]
fn singleton_row_folds_into_bound() {
    let lp = Builder::new(Sense::Minimize, &[0.0, -1.0])
        .col_bounds(0, 0.0, 1.0)
        .row(&[1.0, 1.0], -INF, 10.0) // x + y <= 10
        .row(&[0.0, 1.0], 2.0, INF) // singleton: y >= 2
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "the singleton row must be dropped: {} -> {}",
        lp.num_rows(),
        res.model.num_rows(),
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, -10.0, OPT_TOL, "max y s.t. x+y<=10, y>=2");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A redundant empty row (all coefficients zero, 0 within its window) is dropped
/// without affecting the optimum.
/// max x  s.t.  x ≤ 4,  (0·x in [-1, 1] — redundant),  0 ≤ x.
#[test]
fn redundant_empty_row_dropped() {
    let lp = Builder::new(Sense::Maximize, &[1.0])
        .row(&[1.0], -INF, 4.0)
        .row(&[0.0], -1.0, 1.0) // empty, 0 in [-1,1] -> redundant
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "the empty row must be dropped",
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 4.0, OPT_TOL, "max x s.t. x<=4");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Bound tightening: a constraint implies a stronger box than declared. Tightening
/// keeps the variable, so postsolve width is unchanged and the optimum is intact.
/// min -x - y  s.t.  x + y ≤ 3,  0 ≤ x ≤ 10,  0 ≤ y ≤ 10.
/// Each var's box tightens to ≤ 3 via the row; optimum -3 on x+y=3.
#[test]
fn bound_tightening_preserves_optimum() {
    let lp = Builder::new(Sense::Minimize, &[-1.0, -1.0])
        .col_bounds(0, 0.0, 10.0)
        .col_bounds(1, 0.0, 10.0)
        .row(&[1.0, 1.0], -INF, 3.0)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    // x ≤ 3 and y ≤ 3 are implied by x+y ≤ 3 with the other var ≥ 0.
    for (j, &ub) in res.model.col_upper.iter().enumerate() {
        assert!(ub <= 3.0 + OPT_TOL, "col {j} upper not tightened: {ub}");
    }

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, -3.0, OPT_TOL, "min -x-y s.t. x+y<=3");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A cascade: fixing a variable leaves a singleton row that fixes the next, which
/// the fixpoint loop must chase. min x+y+z s.t. x=1 (fixed), x+y=3, y+z=5.
/// x=1 -> singleton y=2 -> singleton z=3, value 6.
#[test]
fn cascading_reductions_reach_fixpoint() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0, 1.0])
        .col_bounds(0, 1.0, 1.0) // x fixed at 1
        .row(&[1.0, 1.0, 0.0], 3.0, 3.0) // x + y = 3
        .row(&[0.0, 1.0, 1.0], 5.0, 5.0) // y + z = 5
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 6.0, OPT_TOL, "cascade x=1,y=2,z=3");
    assert_close(sol.x[0], 1.0, OPT_TOL, "x");
    assert_close(sol.x[1], 2.0, OPT_TOL, "y");
    assert_close(sol.x[2], 3.0, OPT_TOL, "z");
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Infeasibility detection (presolve proves it without a solve). ---

/// An empty row whose window excludes 0 is infeasible: 0·x = 0 ∉ [1, 2].
#[test]
fn empty_row_excluding_zero_is_infeasible() {
    let lp = Builder::new(Sense::Minimize, &[1.0])
        .row(&[0.0], 1.0, 2.0) // 0 ∉ [1,2]
        .build();
    assert_eq!(presolve_status(&lp), PresolveStatus::Infeasible);
}

/// A singleton row that contradicts the column box empties the variable:
/// x ≥ 5 (singleton) with 0 ≤ x ≤ 1 -> no feasible x.
#[test]
fn contradictory_singleton_is_infeasible() {
    let lp = Builder::new(Sense::Minimize, &[1.0])
        .col_bounds(0, 0.0, 1.0)
        .row(&[1.0], 5.0, INF) // x >= 5, but x <= 1
        .build();
    assert_eq!(presolve_status(&lp), PresolveStatus::Infeasible);
}

// --- Netlib regression: known optima survive presolve+postsolve, model shrinks.

/// afiro through presolve+postsolve still hits −464.7531428571, feasible against
/// the original model, and the reduced model is no larger than the input.
#[test]
fn afiro_optimum_through_presolve() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(res.model.num_cols() <= lp.num_cols(), "n must not grow");
    assert!(res.model.num_rows() <= lp.num_rows(), "m must not grow");
    assert!(res.model.nnz() <= lp.nnz(), "nnz must not grow");

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        -464.7531428571,
        OPT_TOL,
        "afiro via presolve",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// adlittle through presolve+postsolve still hits 225494.96316238036.
#[test]
fn adlittle_optimum_through_presolve() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(res.model.num_cols() <= lp.num_cols());
    assert!(res.model.num_rows() <= lp.num_rows());
    assert!(res.model.nnz() <= lp.nnz());

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        225_494.963_162_380_36,
        OPT_TOL,
        "adlittle via presolve",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// 25fv47 (hard tier) shrinks under presolve **without a solve** — the size drop
/// is the cheap, always-run half of the acceptance criterion. The presolve pass
/// itself is fast; only the downstream solve is minutes-slow, so that part lives
/// in [`fv47_optimum_through_presolve`] behind `#[ignore]`.
#[test]
fn fv47_presolve_shrinks_the_model() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(res.model.num_cols() <= lp.num_cols(), "n must not grow");
    assert!(res.model.num_rows() <= lp.num_rows(), "m must not grow");
    assert!(res.model.nnz() <= lp.nnz(), "nnz must not grow");
    // The hard tier should reduce *somewhere* — at least one dimension shrinks.
    let shrank = res.model.num_cols() < lp.num_cols()
        || res.model.num_rows() < lp.num_rows()
        || res.model.nnz() < lp.nnz();
    assert!(
        shrank,
        "presolve made no reduction on 25fv47 ({}×{}, {} nnz)",
        lp.num_rows(),
        lp.num_cols(),
        lp.nnz(),
    );
}

/// 25fv47 (hard tier) through presolve+postsolve still hits its published optimum
/// 5501.8458883, feasible against the original model. Slow (the downstream solve
/// is minutes in a debug build), so `#[ignore]` like the other hard-tier solves —
/// run with `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate postsolve"]
fn fv47_optimum_through_presolve() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        5_501.845_888_3,
        OPT_TOL,
        "25fv47 via presolve",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Direct postsolve unit checks (no solve). ---

/// An identity log returns the reduced point untouched at full width.
#[test]
fn identity_log_postsolve_is_passthrough() {
    let res = IdentityPresolve.presolve(
        &Builder::new(Sense::Minimize, &[1.0, 1.0])
            .row(&[1.0, 1.0], 0.0, INF)
            .build(),
    );
    let restored = postsolve_roundtrip(&res.reductions, &[7.0, 9.0]);
    assert_eq!(restored, vec![7.0, 9.0]);
}

/// Helper that names the postsolve call for the unit checks.
fn postsolve_roundtrip(log: &Reductions, reduced_x: &[f64]) -> Vec<f64> {
    log.postsolve(reduced_x)
}

/// A model that is entirely fixed reduces to zero columns; postsolve rebuilds the
/// full original vector from the log alone (empty reduced solution).
/// x = 4 (fixed), y = 7 (fixed), no rows.
#[test]
fn all_fixed_postsolves_from_log_only() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .col_bounds(0, 4.0, 4.0)
        .col_bounds(1, 7.0, 7.0)
        .build();
    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.model.num_cols(), 0, "every column fixed and removed");

    let x = res.reductions.postsolve(&[]);
    assert_eq!(x.len(), 2, "postsolve restores both original columns");
    assert_close(x[0], 4.0, OPT_TOL, "x restored");
    assert_close(x[1], 7.0, OPT_TOL, "y restored");
    // The fixed-column contribution must ride in the reduced objective offset.
    assert_close(res.model.obj_offset, 11.0, OPT_TOL, "1·4 + 1·7 folded in");
}

// --- Dependent-equation removal tests. ---

/// A model with two identical equality rows (redundant duplicate): the second
/// row is a dependent equation and is dropped. The optimum is unchanged.
///
///   min x + y  s.t.  x + y = 3  (row 0)
///                    x + y = 3  (row 1, identical — redundant)
///                    x, y >= 0
///
/// The reduced model has one row; the optimum is x=0, y=3 (or x=3, y=0) with
/// objective 3.
#[test]
fn identical_equality_rows_redundant_one_dropped() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .row(&[1.0, 1.0], 3.0, 3.0) // x + y = 3
        .row(&[1.0, 1.0], 3.0, 3.0) // identical — dependent
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "the dependent row must be dropped: {} -> {}",
        lp.num_rows(),
        res.model.num_rows(),
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 3.0, OPT_TOL, "min x+y s.t. x+y=3");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A model with two proportional (but not identical) equality rows; one is
/// redundant. The optimum is unchanged.
///
///   min x + y  s.t.  2x + 4y = 6  (row 0)
///                     x + 2y = 3  (row 1, = row 0 / 2 — dependent)
///                    x, y >= 0
#[test]
fn proportional_equality_rows_redundant_one_dropped() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .row(&[2.0, 4.0], 6.0, 6.0) // 2x + 4y = 6
        .row(&[1.0, 2.0], 3.0, 3.0) // x + 2y = 3, = row 0 / 2
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "the proportional dependent row must be dropped: {} -> {}",
        lp.num_rows(),
        res.model.num_rows(),
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    // Optimal: minimize x+y s.t. x+2y=3, x,y>=0.
    // x = 3-2y, obj = x+y = 3-y.  Minimize = maximize y.  y_max=1.5 (x=0).
    // Minimum objective = 3 - 1.5 = 1.5.
    assert_close(sol.objective, 1.5, OPT_TOL, "min x+y s.t. x+2y=3");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Two equality rows that are proportional in coefficients but have inconsistent
/// RHS: the system is infeasible (presolve should detect it).
///
///   2x + 4y = 6  and  x + 2y = 4  (same pattern, λ=2, but 6 ≠ 2*4).
#[test]
fn inconsistent_proportional_equality_rows_are_infeasible() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .row(&[2.0, 4.0], 6.0, 6.0)
        .row(&[1.0, 2.0], 4.0, 4.0) // inconsistent: 6 ≠ 2*4
        .build();
    assert_eq!(
        presolve_status(&lp),
        PresolveStatus::Infeasible,
        "proportional coefficients with inconsistent RHS must be detected as infeasible",
    );
}

/// Dependent-equation removal with mixed constraints: equality rows are eligible
/// for deduplication; inequality rows are left untouched.
///
///   min x + y + z  s.t.
///     x + y + z >= 5   (inequality — NOT eligible)
///     2x + 2z  = 8     (equality row 0)
///      x +  z  = 4     (equality row 1 = row 0 / 2 — redundant)
///     x, y, z >= 0
#[test]
fn dependent_equality_dropped_inequality_untouched() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0, 1.0])
        .row(&[1.0, 1.0, 1.0], 5.0, INF) // x+y+z >= 5 (ineq)
        .row(&[2.0, 0.0, 2.0], 8.0, 8.0) // 2x+2z = 8
        .row(&[1.0, 0.0, 1.0], 4.0, 4.0) // x+z = 4 (= row 1 / 2)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    // x+z=4 and x+y+z>=5 → y>=1. Minimize x+y+z = (x+z)+y = 4+y, y>=1 → min=5.
    assert_close(
        sol.objective,
        5.0,
        OPT_TOL,
        "min x+y+z s.t. x+y+z>=5, x+z=4",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Doubleton equality substitution: the new reduction added in. ---

/// A doubleton equality substitutes one variable out.
/// min x + y  s.t.  x + 2y = 4,  x >= 0, y >= 0.
/// Substitute x = 4 - 2y; reduced to min (4 - 2y) + y = 4 - y over y in [0, 2].
/// Optimum at y = 2, x = 0: value 2.
#[test]
fn doubleton_equality_substitutes_variable() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .row(&[1.0, 2.0], 4.0, 4.0) // x + 2y = 4
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_cols() < lp.num_cols(),
        "doubleton substitution must remove one column: {} -> {}",
        lp.num_cols(),
        res.model.num_cols(),
    );
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "doubleton substitution must drop the equality row: {} -> {}",
        lp.num_rows(),
        res.model.num_rows(),
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 2.0, OPT_TOL, "min x+y s.t. x+2y=4");
    assert_close(sol.x[0], 0.0, OPT_TOL, "x=0 at optimum");
    assert_close(sol.x[1], 2.0, OPT_TOL, "y=2 at optimum");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Doubleton substitution with a negative coefficient.
/// min x + y  s.t.  x - y = 1,  x >= 0, y >= 0.
/// Substitute x = 1 + y; reduced to min (1+y)+y = 1+2y over y >= 0.
/// Optimum at y = 0, x = 1: value 1.
#[test]
fn doubleton_equality_negative_coefficient() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .row(&[1.0, -1.0], 1.0, 1.0) // x - y = 1
        .build();

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 1.0, OPT_TOL, "min x+y s.t. x-y=1");
    assert_close(sol.x[0], 1.0, OPT_TOL, "x=1");
    assert_close(sol.x[1], 0.0, OPT_TOL, "y=0");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Doubleton substitution preserves the correct objective via the substituted
/// variable objective adjustment.
/// min 3x + y  s.t.  x + y = 2,  x >= 0, y >= 0.
/// Substitute x = 2 - y; reduced: min 3(2-y)+y = 6-2y over y in [0,2].
/// Minimum at y=2, x=0: value 2.
#[test]
fn doubleton_substitution_objective_adjustment() {
    let lp = Builder::new(Sense::Minimize, &[3.0, 1.0])
        .row(&[1.0, 1.0], 2.0, 2.0) // x + y = 2
        .build();

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 2.0, OPT_TOL, "min 3x+y s.t. x+y=2");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Cascading doubleton substitutions.
/// min x + y + z  s.t.  x + y = 1,  y + z = 1,  x,y,z >= 0.
/// Substitute x = 1-y; substitute z = 1-y; reduced: obj = (1-y)+y+(1-y) = 2-y.
/// Minimum at y=1 (x=0, z=0): value 1.
#[test]
fn cascading_doubleton_substitutions() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0, 1.0])
        .row(&[1.0, 1.0, 0.0], 1.0, 1.0) // x + y = 1
        .row(&[0.0, 1.0, 1.0], 1.0, 1.0) // y + z = 1
        .build();

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 1.0, OPT_TOL, "cascading doubleton min 1");
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Aggregator / free-column substitution: longer equality rows. ---

/// The aggregator is **opt-in**: the default `DefaultPresolve` substitutes only
/// doubletons, so a free column in a 3-nonzero equality survives. (Measured
/// net-negative on wall; kept behind the seam — see the type docs.) Same model as
/// `aggregator_free_column_substituted`, but the default presolve must NOT remove
/// the equality pivot, while the answer through default presolve is still correct.
#[test]
fn default_presolve_leaves_long_equality_to_solver() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0, 1.0])
        .col_bounds(0, -INF, INF) // x free
        .row(&[1.0, 1.0, 1.0], 6.0, 6.0) // x + y + z = 6 (3-nonzero equality)
        .row(&[2.0, 1.0, 0.0], -INF, 10.0)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.col_names.iter().any(|n| n == "x0"),
        "default (doubleton-only) presolve must leave the 3-row equality pivot x0 \
         in place; reduced cols: {:?}",
        res.model.col_names,
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 6.0, OPT_TOL, "default path still correct");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A free column is substituted out through a 3-nonzero equality (the aggregator
/// generalisation of the doubleton). `x` free, appears in two rows; the fold into
/// the inequality is fill-bounded so the guard admits it.
/// min x + y + z  s.t.  x + y + z = 6,  2x + y <= 10,  x free, y,z >= 0.
/// Substitute x = 6 - y - z. Reduced: min 6 over y,z >= 0 with -y-2z <= -2.
/// Optimum value 6 (x = 6, y = z = 0 satisfies -0 <= -2? no -> y or z > 0,
/// still objective 6 since obj is constant after substitution).
#[test]
fn aggregator_free_column_substituted() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0, 1.0])
        .col_bounds(0, -INF, INF) // x free
        .row(&[1.0, 1.0, 1.0], 6.0, 6.0) // x + y + z = 6
        .row(&[2.0, 1.0, 0.0], -INF, 10.0) // 2x + y <= 10
        .build();

    let res = DefaultPresolve::with_aggregator().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_cols() < lp.num_cols(),
        "aggregator must remove the free column: {} -> {}",
        lp.num_cols(),
        res.model.num_cols(),
    );
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "aggregator must drop the equality row: {} -> {}",
        lp.num_rows(),
        res.model.num_rows(),
    );

    let sol = solve_via_presolve_agg(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 6.0, OPT_TOL, "min x+y+z s.t. x+y+z=6");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A genuinely-free column with a non-trivial objective: the substitution must
/// fold the eliminated objective coefficient correctly through a longer row.
/// min 2x + 3y + z  s.t.  x + y + 2z = 10,  x free, y,z in [0, 4].
/// Substitute x = 10 - y - 2z; obj = 2(10-y-2z)+3y+z = 20 + y - 3z.
/// Minimum at y=0, z=4: value 20 + 0 - 12 = 8 (x = 10 - 0 - 8 = 2).
#[test]
fn aggregator_free_column_objective_folds() {
    let lp = Builder::new(Sense::Minimize, &[2.0, 3.0, 1.0])
        .col_bounds(0, -INF, INF) // x free
        .col_bounds(1, 0.0, 4.0)
        .col_bounds(2, 0.0, 4.0)
        .row(&[1.0, 1.0, 2.0], 10.0, 10.0) // x + y + 2z = 10
        .build();

    let sol = solve_via_presolve_agg(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 8.0, OPT_TOL, "min 2x+3y+z s.t. x+y+2z=10");
    assert_close(sol.x[0], 2.0, OPT_TOL, "x=2 recovered by postsolve");
    assert_close(sol.x[2], 4.0, OPT_TOL, "z=4 at optimum");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Fill guard: a free column whose elimination would *densify* the matrix past the
/// cap is left in place. `x` free in a 3-nonzero equality, and `x` also appears in
/// three other rows where *neither* dep (`y`, `z`) is present — folding would add 6
/// new nonzeros, reclaiming only 3: net +3 > cap, so the substitution is skipped.
/// The model still solves to the right optimum (just without the reduction).
#[test]
fn aggregator_fill_guard_skips_densifying_substitution() {
    let lp = Builder::new(Sense::Minimize, &[0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        // x0 free; x1=y, x2=z; x3,x4,x5 absorb x0 in dep-free rows.
        .col_bounds(0, -INF, INF)
        .row(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 6.0, 6.0) // x0 + y + z = 6 (equality)
        .row(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], -INF, 20.0) // x0 + x3 <= 20 (no dep)
        .row(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], -INF, 20.0) // x0 + x4 <= 20 (no dep)
        .row(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0], -INF, 20.0) // x0 + x5 <= 20 (no dep)
        .build();

    let res = DefaultPresolve::with_aggregator().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    // The densifying substitution is skipped, so the equality pivot `x0` survives
    // into the reduced model (col names are carried through `emit`). If the guard
    // were absent, x0 would be eliminated and the matrix densified.
    assert!(
        res.model.col_names.iter().any(|n| n == "x0"),
        "fill guard must leave the densifying pivot x0 in place; reduced cols: {:?}",
        res.model.col_names,
    );

    let sol = solve_via_presolve_agg(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_feasible_and_consistent(&lp, &sol);
}

/// Correctness guard: a *bounded* pivot in a longer equality is **not** implied
/// free, so it must NOT be substituted — doing so would silently drop its box
/// constraint. Here `x in [0, 1]` is the binding bound; if presolve wrongly
/// eliminated it the box would be lost and the optimum would be wrong.
/// max x + y + z  s.t.  x + y + z = 10,  x in [0,1], y in [0,4], z in [0,4].
/// All three boxes bind: x=1, y=4, z=4 gives 9 != 10 -> infeasible at the box,
/// so the true model is INFEASIBLE (no point satisfies the equality in-box).
/// Presolve must NOT "fix" this by dropping x's box; it must preserve the model.
#[test]
fn bounded_pivot_in_long_equality_not_substituted() {
    let lp = Builder::new(Sense::Maximize, &[1.0, 1.0, 1.0])
        .col_bounds(0, 0.0, 1.0)
        .col_bounds(1, 0.0, 4.0)
        .col_bounds(2, 0.0, 4.0)
        .row(&[1.0, 1.0, 1.0], 10.0, 10.0) // x + y + z = 10, but max in-box is 9
        .build();

    // Whatever presolve concludes, the verdict must match a plain solve: the model
    // is infeasible, and presolve must not turn it feasible by losing x's box.
    let plain = solve(&lp, &Options::default());
    let status = presolve_status_agg(&lp);
    if status == PresolveStatus::Reduced {
        let sol = solve_via_presolve_agg(&lp);
        assert_eq!(
            sol.status, plain.status,
            "presolve must not change the feasibility verdict by dropping a bounded box",
        );
    } else {
        assert_eq!(
            plain.status,
            Status::Infeasible,
            "presolve declared infeasible; plain solve must agree",
        );
    }
}

/// An *implied-free* bounded pivot IS substitutable: its explicit box is redundant
/// given the deps, so dropping it loses nothing. `x in [0, 100]` but the equality
/// `x + y + z = 6` with y,z in [0,2] forces x in [2, 6] subset [0, 100] -> implied
/// free. Substitution is admitted and lands the optimum.
/// min 5x + y + z  s.t.  x + y + z = 6,  x in [0,100], y,z in [0,2].
/// x = 6 - y - z; obj = 5(6-y-z)+y+z = 30 - 4y - 4z; min at y=z=2: 30-16 = 14.
#[test]
fn implied_free_bounded_pivot_substituted() {
    let lp = Builder::new(Sense::Minimize, &[5.0, 1.0, 1.0])
        .col_bounds(0, 0.0, 100.0) // box [0,100], implied [2,6] -> redundant
        .col_bounds(1, 0.0, 2.0)
        .col_bounds(2, 0.0, 2.0)
        .row(&[1.0, 1.0, 1.0], 6.0, 6.0) // x + y + z = 6
        .build();

    let res = DefaultPresolve::with_aggregator().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_cols() < lp.num_cols(),
        "implied-free pivot must be substituted: {} -> {}",
        lp.num_cols(),
        res.model.num_cols(),
    );

    let sol = solve_via_presolve_agg(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 14.0, OPT_TOL, "min 5x+y+z s.t. x+y+z=6");
    assert_close(sol.x[0], 2.0, OPT_TOL, "x=2 recovered");
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Dominated constraint removal: the second new reduction added in. ---

/// A row whose full activity is always inside [lo, hi] is dropped.
/// max x  s.t.  0 <= x <= 3,   x <= 5  (dominated: act_max=3 <= 5).
/// Dominated row must be dropped; optimum 3.
#[test]
fn dominated_constraint_dropped() {
    let lp = Builder::new(Sense::Maximize, &[1.0])
        .col_bounds(0, 0.0, 3.0)
        .row(&[1.0], f64::NEG_INFINITY, 5.0) // x <= 5, dominated (x <= 3)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_rows() < lp.num_rows(),
        "dominated rows must be dropped: {} -> {}",
        lp.num_rows(),
        res.model.num_rows(),
    );

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 3.0, OPT_TOL, "max x, x in [0,3]");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A row with activity that can exceed its bound is NOT dropped.
/// max x  s.t.  0 <= x <= 10,  x <= 5 (NOT dominated: act_max=10 > 5).
#[test]
fn non_dominated_constraint_kept() {
    let lp = Builder::new(Sense::Maximize, &[1.0])
        .col_bounds(0, 0.0, 10.0)
        .row(&[1.0], f64::NEG_INFINITY, 5.0) // x <= 5, binding
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 5.0, OPT_TOL, "max x s.t. x<=5, x in [0,10]");
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Forcing-row removal: HiGHS rule 6, the missing greenbea reduction. ---

/// A row forced at its activity *minimum* fixes every variable to its low end.
/// max x + y  s.t.  x + y <= 0,  x, y >= 0  ->  x = y = 0 (forced), value 0.
/// act_min = 0 meets the row's upper bound 0, so the only feasible point pins
/// both variables. Presolve fixes them and drops the row (model -> 0 cols, 0 rows).
#[test]
fn forcing_row_at_minimum_fixes_all() {
    let lp = Builder::new(Sense::Maximize, &[1.0, 1.0])
        .col_bounds(0, 0.0, INF)
        .col_bounds(1, 0.0, INF)
        .row(&[1.0, 1.0], -INF, 0.0) // x + y <= 0, both >= 0 -> forced to 0
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.model.num_cols(), 0, "forcing fixes both columns");
    assert_eq!(res.model.num_rows(), 0, "the forcing row is dropped");

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 0.0, OPT_TOL, "max x+y, x+y<=0, x,y>=0");
    assert_close(sol.x[0], 0.0, OPT_TOL, "x forced to 0");
    assert_close(sol.x[1], 0.0, OPT_TOL, "y forced to 0");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A row forced at its activity *maximum* fixes every variable to its high end.
/// min x + y  s.t.  x + y >= 4,  0 <= x,y <= 2  ->  x = y = 2 (forced), value 4.
/// act_max = 4 meets the row's lower bound 4, so both variables pin to upper.
#[test]
fn forcing_row_at_maximum_fixes_all() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .col_bounds(0, 0.0, 2.0)
        .col_bounds(1, 0.0, 2.0)
        .row(&[1.0, 1.0], 4.0, INF) // x + y >= 4, both <= 2 -> forced to 2
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.model.num_cols(), 0, "forcing fixes both columns");

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 4.0, OPT_TOL, "min x+y, x+y>=4, x,y in [0,2]");
    assert_close(sol.x[0], 2.0, OPT_TOL, "x forced to 2");
    assert_close(sol.x[1], 2.0, OPT_TOL, "y forced to 2");
    assert_feasible_and_consistent(&lp, &sol);
}

/// Mixed signs: a negative coefficient flips which bound the forcing pins.
/// min x - y  s.t.  x - y <= -2,  0 <= x <= 1,  1 <= y <= 3.
/// act_min = 1*0 + (-1)*3 = -3, act_max = 1*1 + (-1)*1 = 0. Row upper -2 is NOT
/// met by act_min (-3 != -2), so this row is NOT forced — it is a binding range.
/// Documents that forcing requires an *exact* activity/bound match. Optimum -3.
#[test]
fn forcing_row_mixed_signs_not_forced() {
    let lp = Builder::new(Sense::Minimize, &[1.0, -1.0])
        .col_bounds(0, 0.0, 1.0)
        .col_bounds(1, 1.0, 3.0)
        .row(&[1.0, -1.0], -INF, -2.0)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, -3.0, OPT_TOL, "min x-y, x-y<=-2");
    assert_feasible_and_consistent(&lp, &sol);
}

/// An equality row pinned to its activity bound is a forcing row.
/// min x + y  s.t.  x + y = 0,  x,y >= 0  ->  x = y = 0, value 0.
#[test]
fn forcing_equality_row_pins_all() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 1.0])
        .col_bounds(0, 0.0, INF)
        .col_bounds(1, 0.0, INF)
        .row(&[1.0, 1.0], 0.0, 0.0) // x + y = 0, both >= 0 -> forced to 0
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.model.num_cols(), 0, "equality forcing fixes both");

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 0.0, OPT_TOL, "min x+y, x+y=0, x,y>=0");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A row that is NOT forced (slack exists) is left for the solver.
/// max x + y  s.t.  x + y <= 5,  0 <= x,y <= 10  ->  x + y = 5 binding, value 5.
/// act_min = 0 != 5, so the row does not force; it stays in the reduced model.
#[test]
fn non_forcing_row_kept() {
    let lp = Builder::new(Sense::Maximize, &[1.0, 1.0])
        .col_bounds(0, 0.0, 10.0)
        .col_bounds(1, 0.0, 10.0)
        .row(&[1.0, 1.0], -INF, 5.0)
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert!(
        res.model.num_cols() > 0,
        "a non-forcing row must not fix its columns",
    );
    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 5.0, OPT_TOL, "max x+y, x+y<=5");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A forced fix that contributes to another row folds correctly and stays
/// objective-consistent through postsolve.
/// min x + 2y + z  s.t.
///   x + y = 0       (forcing: x,y >= 0 -> x = y = 0)
///   x + z >= 1      (after x=0: z >= 1)
///   0 <= x,y,z
/// Optimum: x=y=0, z=1, value 1.
#[test]
fn forcing_row_folds_into_other_rows() {
    let lp = Builder::new(Sense::Minimize, &[1.0, 2.0, 1.0])
        .col_bounds(0, 0.0, INF)
        .col_bounds(1, 0.0, INF)
        .col_bounds(2, 0.0, INF)
        .row(&[1.0, 1.0, 0.0], 0.0, 0.0) // x + y = 0 -> forced
        .row(&[1.0, 0.0, 1.0], 1.0, INF) // x + z >= 1
        .build();

    let res = DefaultPresolve::default().presolve(&lp);
    assert_eq!(res.status, PresolveStatus::Reduced);

    let sol = solve_via_presolve(&lp);
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 1.0, OPT_TOL, "x=y=0, z=1");
    assert_close(sol.x[0], 0.0, OPT_TOL, "x forced to 0");
    assert_close(sol.x[1], 0.0, OPT_TOL, "y forced to 0");
    assert_close(sol.x[2], 1.0, OPT_TOL, "z = 1 after fold");
    assert_feasible_and_consistent(&lp, &sol);
}
