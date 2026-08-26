//! Adversarial numerical cases at the `solve()` level — the places a simplex
//! breaks: **free variables**, **equality-heavy systems**, and **degeneracy /
//! cycling**. Each has a hand-computed optimum so a wrong pivot path, a cycle, or
//! a mishandled free column surfaces as a *wrong objective*, not merely a slow or
//! flaky run. Correctness only, never which vertex or how many pivots
//! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)); Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest., Ratio test — choosing the leaving variable each simplex iteration: how far the entering variable can move before some basic variable hits a bound..

mod common;

use common::{
    OPT_TOL, assert_close, assert_feasible_and_consistent, assert_feasible_and_consistent_rel,
};
use einheit_lp::model::{Lp, Sense};
use einheit_lp::simplex::{Driver, Options, solve};
use einheit_lp::solution::Status;

const INF: f64 = f64::INFINITY;
const NEG_INF: f64 = f64::NEG_INFINITY;

/// Assemble an [`Lp`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes
/// into CSC. Shared shape with the other solve()-level test binaries.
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
        name: "adversarial".into(),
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

// --- Free variables -------------------------------------------------------------------------

/// A **free** variable (both bounds infinite) constrained to a finite optimum.
/// `min y  s.t.  x + y = 4,  x ≤ 1,  y free`.
/// y = 4 − x; minimizing y pushes x up to its cap x = 1, so y = 3. Optimum 3.
/// The free y starts nonbasic-at-zero and must be driven negative-free correctly.
#[test]
fn free_variable_reaches_finite_optimum() {
    let lp = build(
        Sense::Minimize,
        &[0.0, 1.0],
        &[(NEG_INF, 1.0), (NEG_INF, INF)], // x ≤ 1 (free below), y fully free
        &[(vec![1.0, 1.0], 4.0, 4.0)],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        3.0,
        OPT_TOL,
        "free var: min y s.t. x+y=4, x<=1",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// A free variable that should settle at a **negative** value — the sign trap.
/// `min x + y  s.t.  x − y = 2,  0 ≤ x ≤ 5,  y free`.
/// y = x − 2; objective x + y = 2x − 2, minimized by x = 0 ⇒ y = −2, objective −2.
#[test]
fn free_variable_optimal_negative() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, 5.0), (NEG_INF, INF)],
        &[(vec![1.0, -1.0], 2.0, 2.0)],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, -2.0, OPT_TOL, "free var settles negative");
    assert_feasible_and_consistent(&lp, &sol);
    // The free variable really is negative at the optimum (would be wrong if the
    // solver clamped a free column at 0).
    let y = sol.x[1];
    assert!(
        y <= -2.0 + OPT_TOL,
        "free y should be ~-2 at optimum, got {y}"
    );
}

/// Two free variables, an unbounded direction: a free column with an open
/// objective direction must be detected as `Unbounded`, not parked at 0.
/// `min x − y  s.t.  x − y = 0,  x,y free`  →  x = y, objective 0 on the whole
/// line — bounded at 0. Tweak: `min -y s.t. x - y = 0, x free, y free` is
/// unbounded (y → +∞, x follows). We assert the unbounded one.
#[test]
fn free_variables_unbounded_direction_detected() {
    let lp = build(
        Sense::Minimize,
        &[0.0, -1.0],
        &[(NEG_INF, INF), (NEG_INF, INF)],
        &[(vec![1.0, -1.0], 0.0, 0.0)], // x = y
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Unbounded,
        "min -y with x=y and both free is unbounded (y->+inf)"
    );
}

// --- Equality-heavy systems -----------------------------------------------------------------

/// A square equality system with a **unique** feasible point — the simplex must
/// recover it exactly regardless of the objective. `x + y = 3, x − y = 1` ⇒
/// x = 2, y = 1; objective `x + y` at that point is 3 (the only feasible value).
#[test]
fn unique_equality_system_is_recovered() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(NEG_INF, INF), (NEG_INF, INF)],
        &[(vec![1.0, 1.0], 3.0, 3.0), (vec![1.0, -1.0], 1.0, 1.0)],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 3.0, OPT_TOL, "unique eq system optimum");
    assert_feasible_and_consistent(&lp, &sol);
    assert_close(sol.x[0], 2.0, 1e-6, "x = 2");
    assert_close(sol.x[1], 1.0, 1e-6, "y = 1");
}

/// A small **Leontief / network-flow**-style equality system: every row is an
/// equality, the matrix is sparse and the feasible region is a single point, so
/// phase 1 must drive every logical out. `n = 4` chained equalities:
/// `x0 = 1, x0 + x1 = 3, x1 + x2 = 4, x2 + x3 = 5` ⇒ x0=1,x1=2,x2=2,x3=3.
/// Objective `Σx = 8`.
#[test]
fn chained_equality_system_unique_solution() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0, 1.0],
        &[(NEG_INF, INF); 4],
        &[
            (vec![1.0, 0.0, 0.0, 0.0], 1.0, 1.0),
            (vec![1.0, 1.0, 0.0, 0.0], 3.0, 3.0),
            (vec![0.0, 1.0, 1.0, 0.0], 4.0, 4.0),
            (vec![0.0, 0.0, 1.0, 1.0], 5.0, 5.0),
        ],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 8.0, OPT_TOL, "chained eq system Σx");
    assert_feasible_and_consistent(&lp, &sol);
}

/// An **inconsistent** equality system must be `Infeasible`, not a bogus optimum.
/// `x + y = 1, x + y = 2` cannot both hold.
#[test]
fn inconsistent_equalities_are_infeasible() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF), (0.0, INF)],
        &[(vec![1.0, 1.0], 1.0, 1.0), (vec![1.0, 1.0], 2.0, 2.0)],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "x+y=1 and x+y=2 is infeasible"
    );
}

// --- Degeneracy / cycling -------------------------------------------------------------------

/// **Beale's cycling example** — the classic LP that cycles forever under naive
/// Dantzig pricing with the textbook tie-break. The anti-cycling fallback
/// (Bland's rule) must drive it to the true optimum.
///
/// `min −0.75 x4 + 150 x5 − 0.02 x6 + 6 x7`  s.t.
///   `0.25 x4 − 60 x5 − 0.04 x6 + 9 x7 ≤ 0`
///   `0.5 x4 − 90 x5 − 0.02 x6 + 3 x7 ≤ 0`
///   `x6 ≤ 1`,  all `x ≥ 0`.
/// Known optimum: **−0.05** (Beale 1955). A solver that cycles never returns;
/// hitting −0.05 proves the anti-cycling path works.
#[test]
fn beale_cycling_example_reaches_optimum() {
    let lp = build(
        Sense::Minimize,
        &[-0.75, 150.0, -0.02, 6.0],
        &[(0.0, INF), (0.0, INF), (0.0, 1.0), (0.0, INF)],
        &[
            (vec![0.25, -60.0, -0.04, 9.0], NEG_INF, 0.0),
            (vec![0.5, -90.0, -0.02, 3.0], NEG_INF, 0.0),
        ],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "Beale's example must terminate at the optimum, not cycle"
    );
    assert_close(sol.objective, -0.05, OPT_TOL, "Beale optimum -0.05");
    assert_feasible_and_consistent(&lp, &sol);
}

/// A **highly degenerate** transportation-style LP: total supply exactly meets
/// demand with many zero-valued basic variables, so a large fraction of pivots
/// are degenerate (step length 0). The optimum is hand-known; the test passes
/// only if the solver makes progress through the degeneracy (anti-cycling) rather
/// than stalling. `3 supplies of 1 each, 3 demands of 1 each, identity-ish costs`.
#[test]
fn highly_degenerate_assignment_reaches_optimum() {
    // 3x3 assignment: x_{ij}, column index i*3 + j. Cost picks the diagonal.
    let n = 9;
    let cost = vec![
        1.0, 9.0, 9.0, // source 0 cheapest to sink 0
        9.0, 1.0, 9.0, // source 1 -> sink 1
        9.0, 9.0, 1.0, // source 2 -> sink 2
    ];
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for i in 0..3 {
        let mut r = vec![0.0; n];
        for j in 0..3 {
            r[i * 3 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0)); // each source ships 1
    }
    for j in 0..3 {
        let mut r = vec![0.0; n];
        for i in 0..3 {
            r[i * 3 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0)); // each sink receives 1
    }
    let lp = build(Sense::Minimize, &cost, &vec![(0.0, 1.0); n], &rows);
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    // Optimal assignment is the diagonal: cost 1+1+1 = 3.
    assert_close(
        sol.objective,
        3.0,
        OPT_TOL,
        "degenerate assignment optimum 3",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// **Regression for** — a feasible but ill-conditioned equality system must reach its optimum at
/// the *default* feasibility tolerance, not be falsely rejected as `Infeasible`.
///
/// The system is a 12×12 **Vandermonde** equality `A x = b` with `A[i][j] = node_i^j`,
/// `node_i = 1 + 0.1·i` (nodes `1.0 … 2.1`), and `b_i = Σ_j A[i][j]` — so `x = 1` is feasible with
/// residual *exactly* zero. Objective `min Σ x` over the box `[0, 2]`, optimum `12` at `x = 1`.
///
/// Vandermonde matrices are notoriously ill-conditioned (`κ ≈ 1e10` here) and the row activities
/// reach `~6700`, so the simplex drives the bound violation down to only `~1.3e-7` on a basic variable
/// of magnitude `~40` — genuinely feasible (`~3e-9` *relative*) but past a bare *absolute* `1e-7`.
/// Before this returned `Infeasible` / objective `NaN`; the **relative feasibility tolerance**
/// (`feas·(1 + |reference|)`) certifies the point. This is the cheap half of the Scaling — multiplies each row and column of the constraint matrix by a positive factor before solving, to improve numerical conditioning. fix;
/// geometric-mean scaling is the deeper half. Asserts only the status + objective (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
#[test]
fn feasible_vandermonde_is_optimal_at_default_tol() {
    let m = 12usize;
    let nodes: Vec<f64> = (0..m).map(|i| 1.0 + (i as f64) * 0.1).collect();
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::with_capacity(m);
    for &node in &nodes {
        let mut coeffs = vec![0.0; m];
        let mut b = 0.0;
        for (j, c) in coeffs.iter_mut().enumerate() {
            let a = node.powi(j as i32);
            *c = a;
            b += a; // RHS for x = ones
        }
        rows.push((coeffs, b, b)); // equality row A·x = b
    }
    let lp = build(Sense::Minimize, &vec![1.0; m], &vec![(0.0, 2.0); m], &rows);

    // Default options — feasibility_tol = 1e-7. The bug surfaced at exactly this tolerance.
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "feasible Vandermonde must be Optimal at the default tol, not falsely Infeasible "
    );
    assert_close(
        sol.objective,
        12.0,
        OPT_TOL,
        "Vandermonde optimum Σx = 12 at x = ones",
    );

    // Feasibility is asserted **relative to the row magnitude**: these rows reach `~6700`, so an
    // absolute `1e-6` residual check would itself falsely reject a genuinely feasible point (the
    // very pitfall is about). `assert_feasible_and_consistent_rel` applies the solver's own
    // relative bar (`feas·(1+|scale|)`), so the test oracle agrees with the certification it gates.
    assert_feasible_and_consistent_rel(&lp, &sol);
}

/// **Masking guard for the relative bar (/ follow-up).** The relative feasibility
/// tolerance is `feas·(1 + max(|v|, |lo|, |hi|))` — it scales the *acceptance band* with the
/// variable/bound magnitude. That is safe (a violating variable sits at `v ≈ bound`, so the
/// admitted absolute violation stays `≈ feas·(1+|bound|)`, bounded by the data), but the property
/// must be **guarded**: the relative bar must never grow so large that a genuinely infeasible
/// LP on a *large-magnitude* row is certified feasible. The existing infeasible tests
/// ([`inconsistent_equalities_are_infeasible`], `disjoint_halfspaces`, `contradictory_constraints`)
/// only exercise origin-scale infeasibility, where the bar is `≈ feas` and the risk does not appear.
///
/// Here `x0` is forced onto a magnitude-`1e6` row that demands `x0 = 5`, while `x0 ∈ [0, 2]`: a
/// genuine infeasibility whose violation lives entirely on a huge row. If `|v|` in the tolerance
/// scale could inflate the band enough to mask it, this is exactly where it would — so the solver
/// must still report `Infeasible` (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)).
#[test]
fn large_magnitude_infeasibility_is_not_masked_by_the_relative_bar() {
    // Row 0: 1e6·x0 = 5e6  ⇒  x0 = 5, but x0 is capped at 2 — infeasible on a magnitude-1e6 row.
    // Row 1: x1 = 1 (a feasible companion, so only row 0 carries the infeasibility).
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, 2.0), (0.0, 2.0)],
        &[
            (vec![1e6, 0.0], 5e6, 5e6), // x0 = 5 required, unreachable in [0, 2]
            (vec![0.0, 1.0], 1.0, 1.0), // x1 = 1, fine
        ],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Infeasible,
        "x0 = 5 is required on a magnitude-1e6 row but capped at 2 — the relative feasibility \
         bar must NOT mask this large-magnitude infeasibility (masking guard)"
    );
}

// =================================================================================================
// Cross-driver adversarial guard — the SAME hard cases must hold under the DUAL driver too.
//
// The cases above run through the default **primal** driver. The **dual** driver's leaving/entering
// choice is a *different* path (the row-wise dual ratio test + its own Bland anti-cycling, not the
// primal Harris/EXPAND — see the dual-driver-validation-gate spec), so primal-green does NOT imply
// dual-green. As the dual becomes the factor-2 lever and heads toward default, DSE
// and BFRT will touch exactly this choose/ratio path — any of them could silently break a
// degenerate or ill-conditioned case. This guard runs each adversarial fixture through BOTH drivers
// and asserts they AGREE on the observable outcome (status, objective, feasibility) — never the
// vertex or the pivot count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.): LPs have optimal ties; the dual may land on a different
// optimal corner). It is GREEN today (measured), so it LOCKS IN the current robustness: a future
// dual-path change that regresses a hard case fails here as a *correctness* failure, not a slow run.
//
// Fixtures mirror the primal tests above (Beale cycling, the highly-degenerate assignment, the
// Vandermonde, the unique/chained equality systems, free variables, and the infeasible/unbounded
// cases). They are rebuilt here rather than shared so this guard is self-contained and the primal
// tests keep their path-specific deep checks (e.g. the free variable settling negative).
// =================================================================================================

/// The observable outcome a fixture must reach — checked identically under each driver.
enum Outcome {
    /// Optimal at this objective; feasibility asserted with the **absolute** band (well-scaled rows).
    Optimal(f64),
    /// Optimal at this objective; feasibility asserted with the **relative** band (large-magnitude
    /// rows, e.g. the Vandermonde — an absolute bar would falsely reject a feasible point).
    OptimalRel(f64),
    /// Provably infeasible — status only (no primal point to check).
    Infeasible,
    /// Provably unbounded — status only.
    Unbounded,
}

/// The highly-degenerate 3×3 assignment fixture (diagonal optimum 3) — built in a helper so
/// [`adversarial_fixtures`] stays a flat literal. Each source ships 1, each sink receives 1.
fn assignment_fixture() -> Lp {
    let n = 9;
    let cost = vec![1.0, 9.0, 9.0, 9.0, 1.0, 9.0, 9.0, 9.0, 1.0];
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for i in 0..3 {
        let mut r = vec![0.0; n];
        for j in 0..3 {
            r[i * 3 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0));
    }
    for j in 0..3 {
        let mut r = vec![0.0; n];
        for i in 0..3 {
            r[i * 3 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0));
    }
    build(Sense::Minimize, &cost, &vec![(0.0, 1.0); n], &rows)
}

/// The 12×12 Vandermonde fixture (feasible at `x = ones`, κ ≈ 1e10, optimum `Σx = 12`) — built
/// in a helper so [`adversarial_fixtures`] stays a flat literal.
fn vandermonde_fixture() -> Lp {
    let m = 12usize;
    let nodes: Vec<f64> = (0..m).map(|i| 1.0 + (i as f64) * 0.1).collect();
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::with_capacity(m);
    for &node in &nodes {
        let mut coeffs = vec![0.0; m];
        let mut b = 0.0;
        for (j, c) in coeffs.iter_mut().enumerate() {
            let a = node.powi(j as i32);
            *c = a;
            b += a;
        }
        rows.push((coeffs, b, b));
    }
    build(Sense::Minimize, &vec![1.0; m], &vec![(0.0, 2.0); m], &rows)
}

/// Every adversarial fixture as `(name, Lp, expected Outcome)`, mirroring the primal tests above.
fn adversarial_fixtures() -> Vec<(&'static str, Lp, Outcome)> {
    vec![
        // Free variable driven to a finite optimum (min y s.t. x+y=4, x≤1, y free) → 3.
        (
            "free_var_finite",
            build(
                Sense::Minimize,
                &[0.0, 1.0],
                &[(NEG_INF, 1.0), (NEG_INF, INF)],
                &[(vec![1.0, 1.0], 4.0, 4.0)],
            ),
            Outcome::Optimal(3.0),
        ),
        // Free variable settling negative (min x+y s.t. x−y=2, 0≤x≤5, y free) → −2.
        (
            "free_var_negative",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(0.0, 5.0), (NEG_INF, INF)],
                &[(vec![1.0, -1.0], 2.0, 2.0)],
            ),
            Outcome::Optimal(-2.0),
        ),
        // Free unbounded direction (min −y s.t. x−y=0, both free) → Unbounded.
        (
            "free_unbounded",
            build(
                Sense::Minimize,
                &[0.0, -1.0],
                &[(NEG_INF, INF), (NEG_INF, INF)],
                &[(vec![1.0, -1.0], 0.0, 0.0)],
            ),
            Outcome::Unbounded,
        ),
        // Unique equality system (x+y=3, x−y=1) → x=2,y=1, objective 3.
        (
            "unique_equality",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(NEG_INF, INF), (NEG_INF, INF)],
                &[(vec![1.0, 1.0], 3.0, 3.0), (vec![1.0, -1.0], 1.0, 1.0)],
            ),
            Outcome::Optimal(3.0),
        ),
        // Chained equality system (Leontief-style) → Σx = 8.
        (
            "chained_equality",
            build(
                Sense::Minimize,
                &[1.0, 1.0, 1.0, 1.0],
                &[(NEG_INF, INF); 4],
                &[
                    (vec![1.0, 0.0, 0.0, 0.0], 1.0, 1.0),
                    (vec![1.0, 1.0, 0.0, 0.0], 3.0, 3.0),
                    (vec![0.0, 1.0, 1.0, 0.0], 4.0, 4.0),
                    (vec![0.0, 0.0, 1.0, 1.0], 5.0, 5.0),
                ],
            ),
            Outcome::Optimal(8.0),
        ),
        // Inconsistent equalities (x+y=1, x+y=2) → Infeasible.
        (
            "inconsistent_equalities",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(0.0, INF), (0.0, INF)],
                &[(vec![1.0, 1.0], 1.0, 1.0), (vec![1.0, 1.0], 2.0, 2.0)],
            ),
            Outcome::Infeasible,
        ),
        // Beale's cycling example → −0.05 (the dual exercises its OWN anti-cycling here).
        (
            "beale_cycling",
            build(
                Sense::Minimize,
                &[-0.75, 150.0, -0.02, 6.0],
                &[(0.0, INF), (0.0, INF), (0.0, 1.0), (0.0, INF)],
                &[
                    (vec![0.25, -60.0, -0.04, 9.0], NEG_INF, 0.0),
                    (vec![0.5, -90.0, -0.02, 3.0], NEG_INF, 0.0),
                ],
            ),
            Outcome::Optimal(-0.05),
        ),
        // Highly-degenerate 3×3 assignment → 3 (diagonal).
        (
            "degenerate_assignment",
            assignment_fixture(),
            Outcome::Optimal(3.0),
        ),
        // Vandermonde: feasible but ill-conditioned (κ ≈ 1e10) → Σx = 12 at x = ones.
        (
            "vandermonde_ill_conditioned",
            vandermonde_fixture(),
            Outcome::OptimalRel(12.0),
        ),
        // Large-magnitude infeasibility on a 1e6 row → Infeasible (the relative bar must not mask it).
        (
            "large_magnitude_infeasible",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(0.0, 2.0), (0.0, 2.0)],
                &[(vec![1e6, 0.0], 5e6, 5e6), (vec![0.0, 1.0], 1.0, 1.0)],
            ),
            Outcome::Infeasible,
        ),
    ]
}

/// **Cross-driver adversarial guard.** Every adversarial fixture above must reach the SAME observable
/// outcome under the **dual** driver as under the primal — status, objective, and feasibility, never
/// the vertex or pivot count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Green today (measured); it locks in the dual's current
/// robustness on the simplex's hard cases (degeneracy, cycling, ill-conditioning, free columns,
/// infeasibility/unboundedness) so DSE, BFRT, and dual-default cannot silently
/// regress one. A divergence (dual stalls / lands a wrong objective / wrongly certifies) fails here.
#[test]
fn adversarial_cases_hold_under_both_drivers() {
    for (name, lp, outcome) in adversarial_fixtures() {
        for driver in [Driver::Primal, Driver::Dual] {
            let opts = Options {
                driver,
                ..Options::default()
            };
            let sol = solve(&lp, &opts);
            match outcome {
                Outcome::Optimal(opt) => {
                    assert_eq!(
                        sol.status,
                        Status::Optimal,
                        "{name} [{driver:?}]: expected Optimal"
                    );
                    assert_close(sol.objective, opt, OPT_TOL, name);
                    assert_feasible_and_consistent(&lp, &sol);
                }
                Outcome::OptimalRel(opt) => {
                    assert_eq!(
                        sol.status,
                        Status::Optimal,
                        "{name} [{driver:?}]: expected Optimal (ill-conditioned)"
                    );
                    assert_close(sol.objective, opt, OPT_TOL, name);
                    assert_feasible_and_consistent_rel(&lp, &sol);
                }
                Outcome::Infeasible => assert_eq!(
                    sol.status,
                    Status::Infeasible,
                    "{name} [{driver:?}]: expected Infeasible (no bogus optimum)"
                ),
                Outcome::Unbounded => assert_eq!(
                    sol.status,
                    Status::Unbounded,
                    "{name} [{driver:?}]: expected Unbounded (not parked at a finite point)"
                ),
            }
        }
    }
}
