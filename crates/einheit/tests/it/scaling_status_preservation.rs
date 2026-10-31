//! **Scaling must preserve a solve's STATUS** — `Infeasible` / `Unbounded` are proofs about the
//! instance (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)), and geometric-mean scaling is a strictly-positive diagonal
//! transform `A[i][j] → row[i]·A[i][j]·col[j]` that leaves the feasible region and the recession
//! cone unchanged. So a scaled solve MUST return the *same* status as the unscaled solve, and the
//! *correct* one: scaling may never turn an infeasible model into a bogus "optimal", nor an
//! unbounded one into a false proof (the soul's *honest and exact* — "when Einheit claims optimal,
//! it is optimal"). This guards the whole scaling choke point (unscale of the primal / recession
//! ray included), which the campaign gate never exercises — it only runs `Optimal` instances.
//!
//! The instances are **decoupled by construction**: the infeasibility / unboundedness lives in
//! well-scaled rows (coefficients ~1, so the *unscaled* solve proves the status cleanly and the test
//! is not measuring a conditioning failure), while a separate tiny-coefficient row supplies the
//! coefficient-magnitude spread that makes the scaler actually **engage** — asserted here as a
//! non-vacuity guard so the scaled arm can never silently degrade to the unscaled one. Correctness
//! only, never the pivot path (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)); Scaling — multiplies each row and column of the constraint matrix by a positive factor before solving, to improve numerical conditioning., Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest..

use einheit::lp::scaling::{GeometricMean, Scaler};
use einheit::lp::simplex::{Options, solve, solve_with_scaler};
use einheit::lp::solution::Status;
use einheit::model::{Lp, Sense};

const INF: f64 = f64::INFINITY;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Lp` (the shared solve()-level shape).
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
        name: "scaling-status".into(),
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

/// Assert the invariant for one instance: the *unscaled* solve reaches `want` (sanity — the fixture
/// is a clean proof), the ungated scaler **engages** (non-vacuity — the scaled arm is real), and
/// both the ungated scaler and the shipped **gated default** preserve `want` after unscaling.
fn assert_status_preserved_under_scaling(lp: &Lp, want: Status, label: &str) {
    let opts = Options::default();

    // Sanity: the unscaled solve proves the status cleanly (coeff-~1 rows carry the proof).
    let unscaled = solve(lp, &opts);
    assert_eq!(
        unscaled.status, want,
        "{label}: the UNSCALED solve must prove {want:?} (got {:?}) — fixture is not a clean proof",
        unscaled.status
    );

    // Non-vacuity: the ungated geometric-mean scaler must actually fire on this matrix, else the
    // "scaled" arm below would silently be the unscaled solve and prove nothing.
    assert!(
        !GeometricMean::ungated().compute(lp).is_identity(),
        "{label}: the ungated scaler must ENGAGE (the tiny-coefficient row supplies the spread) — \
         a vacuous scaled arm proves nothing"
    );

    // The property: scaling is a positive diagonal transform, so the status is invariant. Guard the
    // implementation (scale → solve → unscale) with the always-firing ungated scaler...
    let scaled = solve_with_scaler(lp, &opts, &GeometricMean::ungated());
    assert_eq!(
        scaled.status, want,
        "{label}: the SCALED (ungated) solve must preserve {want:?}, got {:?} — scaling changed a \
         status proof",
        scaled.status
    );

    // and with the shipped gated default (`GeometricMean::default`, the default-on carry).
    // If its residual gate declines it solves unscaled — either way the status must be `want`.
    let scaled_default = solve_with_scaler(lp, &opts, &GeometricMean::default());
    assert_eq!(
        scaled_default.status, want,
        "{label}: the SCALED (gated default) solve must preserve {want:?}, got {:?}",
        scaled_default.status
    );
}

/// **Infeasible under scaling.** The contradiction `x + y ≥ 2` ∧ `x + y ≤ 1` lives in coefficient-1
/// rows (a clean infeasibility proof); a third row `1e-4·z ≤ 1e-4` supplies a 1e4 coefficient spread
/// so the scaler engages. Scaling must still report `Infeasible`, never a bogus optimum.
#[test]
fn scaling_preserves_infeasible_status() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 0.0],
        &[(0.0, 10.0), (0.0, 10.0), (0.0, 10.0)],
        &[
            (vec![1.0, 1.0, 0.0], 2.0, INF),    // x + y >= 2
            (vec![1.0, 1.0, 0.0], -INF, 1.0),   // x + y <= 1   (contradiction)
            (vec![0.0, 0.0, 1e-4], -INF, 1e-4), // 1e-4 z <= 1e-4  (spread source: z <= 1)
        ],
    );
    assert_status_preserved_under_scaling(&lp, Status::Infeasible, "infeasible");
}

/// **Unbounded under scaling.** The recession ray `x = y + 1, (x,y) → ∞` under `min -x` lives in
/// coefficient-1 rows (a clean unbounded proof); a second row `1e-4·z ≤ 1e-4` supplies a 1e4
/// coefficient spread so the scaler engages. Scaling must still report `Unbounded`, never a false
/// optimum along the (unscaled) ray.
#[test]
fn scaling_preserves_unbounded_status() {
    let lp = build(
        Sense::Minimize,
        &[-1.0, 0.0, 0.0],
        &[(0.0, INF), (0.0, INF), (0.0, INF)],
        &[
            (vec![1.0, -1.0, 0.0], -INF, 1.0), // x - y <= 1   (x grows with y => unbounded)
            (vec![0.0, 0.0, 1e-4], -INF, 1e-4), // 1e-4 z <= 1e-4  (spread source: z <= 1)
        ],
    );
    assert_status_preserved_under_scaling(&lp, Status::Unbounded, "unbounded");
}
