//! **The dual-driver correctness gate.**
//!
//! Implements the observable correctness-gate spec
//! (`wiki/architecture/lp-einheit/dual-driver-validation-gate.md`, #136) for the dual simplex
//! driver (#131), staged **ahead** of math's phase-2 — the way the FT validation gate
//! (`tests/sparse_equivalence.rs`) was ready before the FT merge and the EXPAND gate
//! (`tests/expand_ratio_test_gate.rs`) before EXPAND. Every assertion is **observable** (solve
//! results, objective, status, weights vs an exact recompute) — never the dual's internal
//! eta/weight representation, which is a valid-but-implementation-specific choice.
//!
//! ## Activation status (per the spec's sub-issue → gate map)
//!
//! #137 (the phase-2 spine + the `Options { driver: Driver::Dual, .. }` selector) is LIVE, so
//! [`dual_solve`] routes to the **real dual driver** and Gate 1 on the dual-feasible fixtures
//! ([`gate1_dual_matches_primal_on_dual_feasible_fixtures`]) runs unignored — the load-bearing
//! phase-2 correctness check. The rest stay `#[ignore]`d on their **own** remaining dependency, NOT
//! the (now-landed) selector — each `#[ignore]` reason names its real blocker:
//!   * Gate 1 hard-tier — cold Netlib roots aren't dual-feasible at the all-logical basis ⇒ dual
//!     **phase 1** (#141). The spine assumes a dual-feasible start.
//!   * Gate 2 (degeneracy/anti-cycling) — the dual's own EXPAND-equivalent (a later sub-issue).
//!   * Gate 3 (Farkas) — `Infeasible` + the ray come with dual phase 1 (#141).
//!   * Gate 4 (DSE weights) — DSE weight exposure (#139).
//!
//! ## What was live before the dual existed (seam-independent, so it couldn't sit on a stub)
//!
//! The **dual-feasible fixtures** were validated through the PRIMAL driver
//! ([`dual_feasible_fixtures_are_solvable_to_known_optima`], not ignored) *before* #137 — so when
//! Gate 1 flipped on, the only new variable was the dual driver itself, not the fixture.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use lp_einheit::model::{Lp, Sense};
use lp_einheit::mps::parse_mps;
use lp_einheit::simplex::{Driver, Options, solve};
use lp_einheit::solution::{Solution, Status};

// =================================================================================================
// The invocation seam — how the gate forces the dual driver.
//
// #137 landed the driver selector: `Options { driver: Driver::Dual, .. }` composes with the existing
// `solve` (no new overload). This seam now routes to the REAL dual driver, so the activated gates
// assert genuine dual behaviour. The caller's tolerances and iteration cap are preserved — only the
// driver field is overridden — so a gate's `max_iters` (the anti-cycling cap signal) still applies.
// =================================================================================================

/// Solve `lp` with the **dual** driver (#137): the caller's `Options` with `driver` forced to
/// [`Driver::Dual`]. Preserving the rest of `opts` keeps the iteration cap meaningful for the
/// degeneracy gate (a dual stall surfaces as `IterationLimit`, not a silent wrong answer).
fn dual_solve(lp: &Lp, opts: &Options) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            ..opts.clone()
        },
    )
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

/// **Gate 1 (dual-feasible fixtures) — LIVE as of #137.** The dual driver reaches the same optimum
/// as the primal on the dual-feasible fixtures — the milestone spine, dual-feasible start, no
/// phase-1 needed. Observable: objective + feasibility, never the vertex (LPs have ties; the dual
/// may land on a different optimal corner — asserting the vertex would be a false failure). This is
/// the load-bearing phase-2 correctness gate: a dual that drifts off the known optimum fails here.
#[test]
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
/// already passes — the same known-optimum assertion, via the dual.
///
/// STAYS `#[ignore]`d past #137: the phase-2 spine assumes a **dual-feasible start**, but the cold
/// Netlib roots (25fv47/80bau3b) are NOT dual-feasible at the all-logical basis (their reduced costs
/// have invalid signs there). The spine cannot reach these optima until dual **phase 1** (#141,
/// cost-shifting to a dual-feasible basis) lands — activating this on the spine alone would be a
/// false failure, not a real gate. Drop the ignore with #141.
#[test]
#[ignore = "phase-2 spine needs a dual-feasible start; cold Netlib roots need dual phase 1 (#141)"]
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
#[ignore = "#137 selector live, but needs the dual's own anti-cycling (EXPAND-equivalent), a later sub-issue"]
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
#[ignore = "#137 selector live, but Infeasible/Farkas ray needs dual phase 1 (#141); spine assumes a dual-feasible start"]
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
#[ignore = "#137 selector live, but needs DSE weight exposure (#139); observable-oracle pattern from the FT gate"]
fn gate4_dse_weights_match_exact_recompute_through_a_chain() {
    // TODO(#131 DSE): build the through-a-chain weight oracle (DenseInverse btran(e_p) → ‖·‖²),
    // scale-relative tol, resync-trigger assertion, and the perturb-the-stored-weight mutation test.
    // Placeholder kept ignored + non-empty so the gate's intent is recorded and lint-clean.
    let (lp, _opt) = dual_feasible_min();
    let _ = dual_solve(&lp, &Options::default());
}
