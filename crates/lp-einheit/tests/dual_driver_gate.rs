//! **The dual-driver correctness gate (STAGED).**
//!
//! Implements the observable correctness-gate spec
//! (`wiki/architecture/lp-einheit/dual-driver-validation-gate.md`, #136) for the dual simplex
//! driver (#131), staged **ahead** of math's phase-2 — the way the FT validation gate
//! (`tests/sparse_equivalence.rs`) was ready before the FT merge and the EXPAND gate
//! (`tests/expand_ratio_test_gate.rs`) before EXPAND. Every assertion is **observable** (solve
//! results, objective, status, weights vs an exact recompute) — never the dual's internal
//! eta/weight representation, which is a valid-but-implementation-specific choice.
//!
//! ## Why most of this is `#[ignore]` today
//!
//! The dual driver does not exist yet, and there is **no driver selector** on `main` — so the
//! primal-vs-dual oracle (Gate 1), the cross-run anti-cycling check (Gate 2), the dual infeasibility
//! status (Gate 3), and the DSE-weight oracle (Gate 4) cannot *run* until math lands the selector
//! (#137). They are written here against a single `dual_solve()` **seam stub** and marked
//! `#[ignore]` so the file is inert and green on `main`. When #137 lands:
//!   * point `dual_solve()` at the real selector (one `TODO(#137)` edit), and
//!   * drop the `#[ignore]` on each gate as its #131 sub-issue lands, per the spec's
//!     sub-issue → gate activation map.
//!
//! ## What IS live today (seam-independent, so it can't sit on a stub)
//!
//! The **dual-feasible fixtures** are real and **validated now through the PRIMAL driver**
//! ([`dual_feasible_fixtures_are_solvable_to_known_optima`], not ignored). The spec's Gate 1 needs a
//! dual-feasible start; constructing one is a real test-authoring dependency, so we build it and
//! prove it correct (feasible, bounded, known optimum) *before* the dual exists — when the gate
//! flips on, the only new variable is the dual driver itself, not the fixture.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use lp_einheit::model::{Lp, Sense};
use lp_einheit::mps::parse_mps;
use lp_einheit::simplex::{Options, solve};
use lp_einheit::solution::{Solution, Status};

// =================================================================================================
// The invocation seam — how the gate forces the dual driver.
//
// TODO(#137): when math lands the driver selector, point this at it. Expected shape (per the seam
// coordination): `Options { driver: Driver::Dual, .. }` reusing `solve`, OR
// `solve_with_driver(lp, opts, Driver::Dual)`. Until then it routes to the PRIMAL `solve` so the
// non-ignored fixture-validation test below actually exercises the fixtures; every gate that needs
// the *dual* specifically is `#[ignore]`d, so this primal fallback never gives a false dual pass.
// =================================================================================================

/// Solve `lp` with the **dual** driver. STUB: routes to the primal `solve` until #137 lands the
/// selector — so the `#[ignore]`d gates compile and the live fixture test runs, without ever
/// claiming a dual result the dual didn't produce (the gates that assert dual-specific behaviour
/// stay ignored until the seam is real).
fn dual_solve(lp: &Lp, opts: &Options) -> Solution {
    // TODO(#137): `solve_with_driver(lp, opts, Driver::Dual)` or `solve(lp, &Options{ driver: Dual, .. })`.
    solve(lp, opts)
}

// =================================================================================================
// Dual-feasible fixtures (spec Gate 1 construction (a)) — LIVE, validated via the primal today.
// =================================================================================================

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC). Shared shape
/// with the other solve()-level test binaries.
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
        name: "dual-gate".into(),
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

/// **Spec Gate-1 dual-feasible construction (a):** a `min` with **non-negative objective
/// coefficients** and **`≤` rows** (`lo = −∞`), so at the all-logical/slack basis every reduced
/// cost is `c_j ≥ 0` — already **dual-feasible**, no phase 1 needed. This is exactly the start the
/// dual phase-2 spine needs. The primal optimum is the origin-ward vertex; we return the fixture
/// with its known optimum so the gate (and this validation test) can assert it.
///
/// `min  3 x0 + 2 x1 + 4 x2`  s.t.  `x0 + x1 + x2 ≤ 5`,  `2 x0 + x2 ≤ 4`,  `x ≥ 0`.
/// All `c_j ≥ 0` and the rows are `≤`, so `x = 0` is optimal (objective 0) — dual-feasible at the
/// slack basis, and the trivial primal optimum makes the known value unambiguous.
fn dual_feasible_min() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[3.0, 2.0, 4.0],
        &[(0.0, f64::INFINITY); 3],
        &[
            (vec![1.0, 1.0, 1.0], f64::NEG_INFINITY, 5.0),
            (vec![2.0, 0.0, 1.0], f64::NEG_INFINITY, 4.0),
        ],
    );
    (lp, 0.0)
}

/// A second dual-feasible fixture with a **non-trivial** optimum, so the gate proves the dual moves
/// off the slack basis and still agrees with the primal. Forces a positive lower bound on the
/// activity via a `≥`-style row rewritten as `≤` on negated coefficients keeps it dual-feasible:
/// `min 1 x0 + 1 x1` s.t. `−x0 − x1 ≤ −3` (i.e. `x0 + x1 ≥ 3`), `x ≥ 0`. The negated row keeps the
/// slack-basis reduced costs `≥ 0` (costs are non-negative); optimum is `3` at any `x0+x1=3`.
fn dual_feasible_min_nontrivial() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, f64::INFINITY); 2],
        &[(vec![-1.0, -1.0], f64::NEG_INFINITY, -3.0)],
    );
    (lp, 3.0)
}

/// **LIVE (not ignored).** Validates the dual-feasible fixtures are genuinely solvable to their
/// stated optima — via the **primal** driver, the free oracle — *before* the dual exists. This is
/// the staging guarantee: when `dual_solve` flips to the real dual (Gate 1 below), the only new
/// variable is the dual driver, never the fixture. A wrong fixture would fail here, today.
#[test]
fn dual_feasible_fixtures_are_solvable_to_known_optima() {
    for (lp, opt) in [dual_feasible_min(), dual_feasible_min_nontrivial()] {
        let sol = solve(&lp, &Options::default());
        assert_eq!(
            sol.status,
            Status::Optimal,
            "dual-feasible fixture must be Optimal under the primal oracle: {}",
            lp.name
        );
        assert_close(sol.objective, opt, OPT_TOL, "dual-feasible fixture optimum");
        assert_feasible_and_consistent(&lp, &sol);
    }
}

// =================================================================================================
// Gate 1 — dual-vs-primal same-optimum oracle (the spine). #[ignore] until #137.
// =================================================================================================

/// Hard Netlib instances both drivers solve — assert the dual hits the SAME known optimum as the
/// primal already does (value, never the vertex). Spec Gate 1.
const HARD_TIER: &[(&str, f64)] = &[
    ("25fv47.mps", 5_501.845_888_3),
    ("80bau3b.mps", 987_224.192_41),
];

/// **Gate 1 (dual-feasible fixtures).** The dual driver reaches the same optimum as the primal on
/// the dual-feasible fixtures — the milestone spine, dual-feasible start, no phase 1. Observable:
/// objective + feasibility, never the vertex (LPs have ties; the dual may land on a different
/// optimal corner — asserting the vertex would be a false failure).
#[test]
#[ignore = "needs the #137 dual driver selector; staged ahead of phase-2 (see dual_solve TODO)"]
fn gate1_dual_matches_primal_on_dual_feasible_fixtures() {
    for (lp, opt) in [dual_feasible_min(), dual_feasible_min_nontrivial()] {
        let opts = Options::default();
        let primal = solve(&lp, &opts);
        let dual = dual_solve(&lp, &opts);
        assert_eq!(
            dual.status,
            Status::Optimal,
            "dual must reach Optimal: {}",
            lp.name
        );
        assert_close(dual.objective, opt, OPT_TOL, "dual optimum vs known");
        assert_close(
            dual.objective,
            primal.objective,
            OPT_TOL,
            "dual optimum vs primal (cross-check)",
        );
        assert_feasible_and_consistent(&lp, &dual);
    }
}

/// **Gate 1 (hard Netlib tier).** The dual hits the published optima on the instances the primal
/// already passes — the same known-optimum assertion, via the dual. Slow; `#[ignore]` like the
/// primal hard-tier tests.
#[test]
#[ignore = "needs the #137 dual driver selector + slow hard Netlib; staged ahead of phase-2"]
fn gate1_dual_matches_known_optima_hard_tier() {
    for &(name, opt) in HARD_TIER {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|_| panic!("{name} must parse"));
        let opts = Options::default();
        let primal = solve(&lp, &opts);
        let dual = dual_solve(&lp, &opts);
        assert_eq!(dual.status, Status::Optimal, "{name}: dual Optimal");
        assert_close(
            dual.objective,
            opt,
            OPT_TOL,
            "dual hard-tier optimum vs known",
        );
        assert_close(
            dual.objective,
            primal.objective,
            OPT_TOL,
            "dual vs primal on {name}",
        );
        assert_feasible_and_consistent(&lp, &dual);
    }
}

// =================================================================================================
// Gate 2 — degeneracy & anti-cycling (terminate, not stall). #[ignore] until #137.
// =================================================================================================

/// A small, highly-degenerate LP (many constraints through one vertex) the primal solves — the
/// dual must also terminate at the optimum within a bounded iteration budget, NOT hit the cap (a
/// cap-hit on an instance the primal solves is the cycle/stall signal). Spec Gate 2: cross-run BOTH
/// drivers on the IDENTICAL Lp. NOTE: the dual ratio test is a different `choose` path than the
/// primal Harris/EXPAND, so this exercises the dual's OWN anti-cycling — EXPAND's primal gate does
/// not cover it (spec refinement 5).
#[test]
#[ignore = "needs the #137 dual driver selector + the dual's own EXPAND-equivalent; staged ahead"]
fn gate2_dual_terminates_on_a_degenerate_lp() {
    // Reuse the degenerate-box construction from the EXPAND gate's anti-cycling case: min −Σx over
    // [0,1]^n with diagonal x_j ≤ 1 rows plus redundant x_j+x_{j+1} ≤ 2 rows (slack at all-ones).
    let n = 16usize;
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for j in 0..n {
        let mut c = vec![0.0; n];
        c[j] = 1.0;
        rows.push((c, f64::NEG_INFINITY, 1.0));
    }
    for j in 0..n {
        let mut c = vec![0.0; n];
        c[j] = 1.0;
        c[(j + 1) % n] = 1.0;
        rows.push((c, f64::NEG_INFINITY, 2.0));
    }
    let lp = build(Sense::Minimize, &vec![-1.0; n], &vec![(0.0, 1.0); n], &rows);
    let opt = -(n as f64);
    let opts = Options::default();

    let primal = solve(&lp, &opts);
    let dual = dual_solve(&lp, &opts);
    // The failure signal is the dual hitting the cap (cycle/stall) where the primal solves.
    assert_eq!(
        primal.status,
        Status::Optimal,
        "primal solves the degenerate LP"
    );
    assert_ne!(
        dual.status,
        Status::IterationLimit,
        "dual stalled/cycled on a degenerate LP the primal solves — anti-cycling failed"
    );
    assert_eq!(
        dual.status,
        Status::Optimal,
        "dual must reach Optimal, not stall"
    );
    assert_close(dual.objective, opt, OPT_TOL, "dual degenerate-LP optimum");
    assert_feasible_and_consistent(&lp, &dual);
}

// =================================================================================================
// Gate 3 — Farkas-ray infeasibility certificate (status floor today). #[ignore] until #137.
// =================================================================================================

/// The dual must report `Infeasible` (a dual-unbounded ray = Farkas certificate of primal
/// infeasibility), never `Optimal` or an iteration cap. Reuses the `solve_status.rs` infeasible
/// constructions. Spec Gate 3: status-only until dual phase-1 surfaces the ray on `Solution` (no
/// ray field today — verified against main); the certificate check (`yᵀA ≤ 0, yᵀb > 0`) is added
/// when the API exposes the ray.
#[test]
#[ignore = "needs the #137 dual driver selector; certificate check waits on dual phase-1 ray exposure"]
fn gate3_dual_reports_infeasible_as_a_proof() {
    // Contradictory: x ≥ 2 and x ≤ 1 (x ≥ 0). No feasible point.
    let contradictory = build(
        Sense::Minimize,
        &[1.0],
        &[(0.0, f64::INFINITY)],
        &[
            (vec![1.0], 2.0, f64::INFINITY),     // x ≥ 2
            (vec![1.0], f64::NEG_INFINITY, 1.0), // x ≤ 1
        ],
    );
    let dual = dual_solve(&contradictory, &Options::default());
    assert_eq!(
        dual.status,
        Status::Infeasible,
        "dual must certify infeasibility (Farkas), not return Optimal or hit the cap"
    );
}

// =================================================================================================
// Gate 4 — DSE-weight sanity vs exact recompute through a chain. #[ignore] until #137 + DSE.
// =================================================================================================

/// **Gate 4 (placeholder for the DSE-weight oracle).** When dual steepest-edge lands, drive ≥2 dual
/// pivots and assert the dual's UPDATED weight `wₚ` matches the EXACT `‖B⁻ᵀeₚ‖²` (computed via the
/// `DenseInverse` oracle's `btran` — verified available on main) to a scale-relative tolerance, NOT
/// bit-for-bit; assert the resync trigger fires on a long chain; mutation-test by perturbing the
/// DUAL DRIVER's stored weight (must FAIL vs the recompute), mirroring the FT gate. Inert until the
/// DSE sub-issue exposes the weights.
#[test]
#[ignore = "needs the #137 dual driver + DSE weight exposure; observable-oracle pattern from the FT gate"]
fn gate4_dse_weights_match_exact_recompute_through_a_chain() {
    // TODO(#131 DSE): build the through-a-chain weight oracle (DenseInverse btran(e_p) → ‖·‖²),
    // scale-relative tol, resync-trigger assertion, and the perturb-the-stored-weight mutation test.
    // Placeholder kept ignored + non-empty so the gate's intent is recorded and lint-clean.
    let (lp, _opt) = dual_feasible_min();
    let _ = dual_solve(&lp, &Options::default());
}
