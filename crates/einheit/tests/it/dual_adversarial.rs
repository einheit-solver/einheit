//! **Dual-driver adversarial regression suite** — the hard simplex cases run
//! *specifically through the dual driver*, with the **primal as the oracle**.
//!
//! The cross-driver guard in `adversarial_numerics.rs` already runs the shared adversarial roster
//! through both drivers; the dual gates in `dual_driver_gate.rs` pin Gates 1–4. What is
//! **missing**, and what Gate 2 of the dual driver's correctness-gate specification explicitly
//! calls for, is a set of **small, hand-built fixtures that stress the dual's OWN ratio-test
//! paths** — degeneracy (zero-length dual steps), bound flips (the BFRT territory), and the
//! dual-unbounded mirror — where the dual's leaving-row choice and anti-cycling are the
//! load-bearing machinery, not a path the primal happens to share.
//!
//! These are the places a future **DSE**, **BFRT**, or **cost
//! perturbation** change could silently regress the *dual* while the *primal*
//! stays green — so a primal-only or cross-driver-agreement check would not catch it.
//! Each fixture is solved both ways on the **identical `Model`** and the dual must reach
//! the SAME observable outcome as the primal: status, objective, and original-space
//! feasibility — **never** the optimal vertex or the pivot count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.); LPs
//! have optimal ties and the dual legitimately lands on a different corner). Where a
//! test must prove the dual genuinely *traversed* a degenerate path rather than
//! short-circuiting, it asserts an **inequality** (`0 < iters < cap`), which is
//! robust to nondeterminism, never an iteration *equality*.
//!
//! **Presolve pin.** These tests gate the DRIVER on the raw model, so the `primal`/`dual` helpers
//! below pin `presolve: PresolveMode::Off`. `Options::default()` presolves (`PresolveMode::Auto`);
//! its bound-tightening would otherwise reduce some fixtures before the dual runs (e.g. proving an
//! infeasible box directly) — shadowing the very path under test, exactly as it broke the existing
//! dual gates.

use crate::common;

use common::{
    OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel,
};
use einheit::lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;
const NEG_INF: f64 = f64::NEG_INFINITY;

/// A generous iteration cap for the small fixtures here: every one solves in a
/// handful of pivots, so a dual that *stalls* or *cycles* blows past this and trips
/// the `iters < CAP` assertion as a correctness failure rather than hanging the suite.
const STALL_CAP: u64 = 10_000;

/// Assemble a [`Model`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC)
/// — the shared shape with the other `solve()`-level test binaries.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Model {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            assert_eq!(coeffs.len(), n, "row {i} width mismatch");
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Model {
        name: "dual-adversarial".into(),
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

/// Solve `lp` with the **primal** driver (the oracle), presolve pinned off and the
/// stall cap applied so a divergence shows as a wrong/limit status, not a hang.
///
/// `PresolveMode::Off` gates the DRIVER on the raw model: `Auto` (the default) fires
/// above the row threshold, which would reduce some fixtures before the driver runs
/// (see the module note) — shadowing the very path under test.
fn primal(lp: &Model) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Primal,
            presolve: PresolveMode::Off,
            max_iters: STALL_CAP,
            ..Options::default()
        },
    )
}

/// Solve `lp` with the **dual** driver, presolve pinned off (gate the DRIVER on the raw model) and
/// the stall cap applied (a dual cycle surfaces as `IterationLimit`, never a silent wrong answer or
/// a hang).
fn dual(lp: &Model) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            max_iters: STALL_CAP,
            ..Options::default()
        },
    )
}

/// The shared assertion for the **Optimal** fixtures: the dual reaches the same
/// optimum as the primal oracle on the identical `Model`, with a feasible original-space
/// point, and **terminates** (`iters < cap` — it did not stall or cycle). Objective +
/// status + feasibility only; never the vertex or an iteration *equality*
/// (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). The stall cap is the anti-cycling guard; pivot *count* is not an
/// invariant, so the only iteration assertion is the one-sided `< cap`.
#[track_caller]
fn assert_dual_matches_primal_optimal(name: &str, lp: &Model) {
    let p = primal(lp);
    let d = dual(lp);

    assert_eq!(
        p.status,
        Status::Optimal,
        "{name}: primal oracle must be Optimal (the instance is solvable)",
    );
    assert_eq!(
        d.status,
        Status::Optimal,
        "{name}: dual must reach Optimal too — a stall/cycle shows here as IterationLimit \
         (dual took {} of {STALL_CAP} pivots)",
        d.iters,
    );
    assert_close(
        d.objective,
        p.objective,
        OPT_TOL,
        &format!("{name}: dual optimum vs primal oracle"),
    );
    assert_feasible_and_consistent(lp, &d);
    // The dual terminated below the cap — it drove through the degenerate/boxed path
    // without cycling. A one-sided inequality, never an equality: the pivot *count* is
    // not an invariant (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)), only "it finished" is.
    assert!(
        d.iters < STALL_CAP,
        "{name}: dual hit the stall cap ({STALL_CAP}) — a cycle or stall on a fixture \
         the primal solves in {} pivots",
        p.iters,
    );
}

// --- Degeneracy: zero-length dual steps stress the leaving-row choice + anti-cycling.

/// **Highly-degenerate 5×5 assignment / transportation LP.** Supply exactly meets
/// demand (each of 5 sources ships 1, each of 5 sinks receives 1), so a large
/// fraction of basic variables sit at zero and most dual ratio-test steps have
/// **zero length** — the classic degeneracy that stalls a dual ratio test without
/// anti-cycling. The diagonal is cheap (cost 1) and off-diagonal expensive (cost 5),
/// so the unique optimal *value* is 5 (the diagonal assignment), even though many
/// optimal *vertices* exist. The dual must drive through the degeneracy to that
/// value, not stall. Larger than the 3×3 in `adversarial_numerics.rs` so the
/// degenerate basis is deeper.
#[test]
fn dual_solves_degenerate_5x5_assignment() {
    let n = 25;
    let mut cost = vec![5.0; n];
    for i in 0..5 {
        cost[i * 5 + i] = 1.0; // diagonal cheapest
    }
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for i in 0..5 {
        let mut r = vec![0.0; n];
        for j in 0..5 {
            r[i * 5 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0)); // each source ships exactly 1
    }
    for j in 0..5 {
        let mut r = vec![0.0; n];
        for i in 0..5 {
            r[i * 5 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0)); // each sink receives exactly 1
    }
    let lp = build(Sense::Minimize, &cost, &vec![(0.0, 1.0); n], &rows);
    assert_dual_matches_primal_optimal("degenerate_5x5_assignment", &lp);
}

/// **Tie-rich dual ratio test.** A single equality over many identical columns:
/// `min Σx s.t. Σx = 3`, each `x ∈ [0, 1]` (n = 5). Every column is interchangeable,
/// so the dual ratio test faces a wall of ties at each step — exactly where a naive
/// tie-break can cycle. The optimal *value* is 3 (any 3 columns at 1, the rest at 0);
/// the dual must pick a consistent leaving row and terminate at 3, regardless of
/// which optimal vertex it lands on.
#[test]
fn dual_solves_tie_rich_ratio_test() {
    let n = 5;
    let lp = build(
        Sense::Minimize,
        &vec![1.0; n],
        &vec![(0.0, 1.0); n],
        &[(vec![1.0; n], 3.0, 3.0)],
    );
    assert_dual_matches_primal_optimal("tie_rich_ratio_test", &lp);
}

/// **Beale's cycling example through the dual.** The textbook LP that cycles forever under naive
/// primal Dantzig pricing — here driven by the *dual*, whose leaving/entering choice is a
/// different path with its own anti-cycling fallback. Reaching the known optimum (−0.05) proves the
/// dual's anti-cycling engages; a cycle surfaces as the stall cap. (The primal version lives in
/// `adversarial_numerics.rs`; this pins the dual path independently, because the dual carries its
/// own EXPAND-equivalent anti-cycling.)
#[test]
fn dual_solves_beale_cycling_example() {
    let lp = build(
        Sense::Minimize,
        &[-0.75, 150.0, -0.02, 6.0],
        &[(0.0, INF), (0.0, INF), (0.0, 1.0), (0.0, INF)],
        &[
            (vec![0.25, -60.0, -0.04, 9.0], NEG_INF, 0.0),
            (vec![0.5, -90.0, -0.02, 3.0], NEG_INF, 0.0),
        ],
    );
    let p = primal(&lp);
    let d = dual(&lp);
    assert_eq!(p.status, Status::Optimal, "primal oracle Optimal on Beale");
    assert_eq!(
        d.status,
        Status::Optimal,
        "dual must terminate at Beale's optimum, not cycle (took {} of {STALL_CAP})",
        d.iters,
    );
    assert_close(d.objective, -0.05, OPT_TOL, "Beale optimum via dual");
    assert_close(d.objective, p.objective, OPT_TOL, "dual vs primal (Beale)");
    assert_feasible_and_consistent(&lp, &d);
    assert!(d.iters < STALL_CAP, "dual cycled on Beale (hit the cap)");
}

// --- Bound flips: the BFRT territory — many boxed variables crossing bounds.

/// **Bound-flip-rich boxed LP.** Six variables each boxed `[0, 2]` with a single
/// budget row `Σx ≤ 7`: the optimum drives three variables to their upper bound and
/// the budget binds at 7, so the dual must move several variables *across* their box
/// (lower↔upper) — the bound-flip path the future BFRT optimizes. Optimal
/// value −7 (`min −Σx`). The dual must reach −7 via correct bound handling, not park
/// a boxed variable mid-interval.
#[test]
fn dual_handles_bound_flips_on_a_boxed_lp() {
    let n = 6;
    let lp = build(
        Sense::Minimize,
        &vec![-1.0; n],
        &vec![(0.0, 2.0); n],
        &[(vec![1.0; n], NEG_INF, 7.0)],
    );
    let p = primal(&lp);
    let d = dual(&lp);
    assert_eq!(p.status, Status::Optimal, "primal oracle Optimal (boxed)");
    assert_eq!(d.status, Status::Optimal, "dual Optimal (boxed)");
    assert_close(d.objective, -7.0, OPT_TOL, "boxed budget optimum via dual");
    assert_close(d.objective, p.objective, OPT_TOL, "dual vs primal (boxed)");
    assert_feasible_and_consistent(&lp, &d);
    // The budget row must bind at 7 in the dual's solution — an instance property
    // (the optimum is on the budget face), independent of which vertex was reached.
    let budget: f64 = d.x.iter().sum();
    assert_close(
        budget,
        7.0,
        OPT_TOL,
        "the budget Σx must bind at 7 at the optimum",
    );
}

/// **Negative lower bounds + a free-ish box.** Variables boxed `[-1, 1]` with an
/// equality `x0 + x1 + x2 = 0` forces cancellation across signed bounds — the dual
/// ratio test must flip variables to their *lower* (negative) bound, not just the
/// upper. `min x0 − x1` pulls `x0` to −1 and `x1` to +1, with `x2 = 0`; optimum −2.
#[test]
fn dual_handles_signed_box_bound_flips() {
    let lp = build(
        Sense::Minimize,
        &[1.0, -1.0, 0.0],
        &[(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)],
        &[(vec![1.0, 1.0, 1.0], 0.0, 0.0)],
    );
    let p = primal(&lp);
    let d = dual(&lp);
    assert_eq!(
        p.status,
        Status::Optimal,
        "primal oracle Optimal (signed box)"
    );
    assert_eq!(d.status, Status::Optimal, "dual Optimal (signed box)");
    assert_close(d.objective, -2.0, OPT_TOL, "signed-box optimum via dual");
    assert_close(
        d.objective,
        p.objective,
        OPT_TOL,
        "dual vs primal (signed box)",
    );
    assert_feasible_and_consistent(&lp, &d);
}

// --- Status correctness through the dual: the Unbounded mirror + an infeasible box.

/// **Dual-unbounded mirror (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)).** An *unbounded primal* is a
/// *dual-infeasible* problem; the dual driver must still detect and report
/// `Unbounded` (via its primal-feasibility loop), not a false `Optimal` or an
/// iteration-cap guess. `max x0 s.t. x0 − x1 ≤ 1, x ≥ 0`: `x1` absorbs any increase
/// in `x0`, so `x0 → +∞`. The dual mirror of the unbounded case — covered here as a dedicated
/// dual fixture, distinct from the free-variable unbounded case the cross-driver guard
/// already runs.
#[test]
fn dual_reports_unbounded_not_a_false_optimum() {
    let lp = build(
        Sense::Maximize,
        &[1.0, 0.0],
        &[(0.0, INF), (0.0, INF)],
        &[(vec![1.0, -1.0], NEG_INF, 1.0)],
    );
    let p = primal(&lp);
    let d = dual(&lp);
    assert_eq!(p.status, Status::Unbounded, "primal oracle: Unbounded");
    assert_eq!(
        d.status,
        Status::Unbounded,
        "dual must report Unbounded (the primal is unbounded ⇒ the dual is infeasible), \
         not a false Optimal or an iteration-cap stall (took {} of {STALL_CAP})",
        d.iters,
    );
}

/// **Infeasible under a box, through the dual (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)).** A budget that the
/// box cannot satisfy: `x0 + x1 + x2 ≥ 5` with each `x ∈ [0, 1]` (max sum 3 < 5). The
/// dual must certify `Infeasible` (a dual-unbounded ray), never a bogus optimum or a
/// cap hit. Complements `dual_driver_gate.rs`'s contradictory-singleton case with a
/// box-bounded, multi-variable infeasibility (a non-trivial leaving row).
#[test]
fn dual_certifies_infeasible_under_a_box() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0],
        &[(0.0, 1.0); 3],
        &[(vec![1.0, 1.0, 1.0], 5.0, INF)], // Σx ≥ 5 unreachable in [0,1]³
    );
    let p = primal(&lp);
    let d = dual(&lp);
    assert_eq!(p.status, Status::Infeasible, "primal oracle: Infeasible");
    assert_eq!(
        d.status,
        Status::Infeasible,
        "dual must certify Infeasible under the box, not return Optimal or hit the cap",
    );
}

// --- Wide dynamic range: near-singular-basis pivot-selection + LU robustness.

/// **Wide-dynamic-range equality system, through the dual.** A 3×3 equality
/// system whose constraint matrix spans ~`1e12` in coefficient magnitude (`1e6`
/// alongside `1e-6` in the *same* basis), with a **unique** solution so the optimum is
/// forced regardless of objective ties:
///
/// ```text
///   1e6·x0 +      x1            = 1e6 + 2
///             x1 + 1e-6·x2      = 3
///                       x2      = 1e6
/// ```
///
/// Back-substituting: `x2 = 1e6` ⇒ `x1 = 3 − 1e-6·1e6 = 2` ⇒ `x0 = (1e6 + 2 − 2)/1e6 = 1`,
/// so the unique point is `x = (1, 2, 1e6)` and `min Σx` has the proven optimum
/// `1_000_003`. This is the place a near-singular basis bites: the simplex must invert
/// columns whose entries differ by twelve orders of magnitude, so the ratio test's
/// largest-pivot tiebreak and the sparse LU's eta-update stability
/// are the load-bearing machinery — distinct from the *single* large row in
/// `large_magnitude_infeasible` (where only one coefficient is extreme and no inversion
/// mixes the scales). A DSE, BFRT, or cost-perturbation change could
/// silently regress the dual here while every other gate stays green.
///
/// Solved through BOTH drivers on the identical `Model`; the dual must reach the same observable
/// outcome as the primal oracle. Feasibility and objective use the **relative** band
/// (`assert_feasible_and_consistent_rel`, `assert_close_rel`): a row activity of `~1e6` makes an
/// absolute `1e-6` bar itself a false-failure — the relative bar mirrors the solver's own
/// certification, the same discipline the Vandermonde fixture uses. Objective + status +
/// feasibility only, never the vertex or pivot count (REQ-CORRECT-01 (When Einheit reports OPTIMAL,
/// the returned solution is feasible and its objective equals the proven optimum within
/// tolerances.), REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an
/// absolute/relative feasibility tolerance.) and
/// REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode —
/// timing, search path, and which optimal solution is returned may vary run to run, but the
/// reported optimal objective value is always the true optimum.)).
#[test]
fn dual_solves_wide_dynamic_range_system() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0],
        &[(0.0, INF), (0.0, INF), (0.0, INF)],
        &[
            (vec![1e6, 1.0, 0.0], 1e6 + 2.0, 1e6 + 2.0),
            (vec![0.0, 1.0, 1e-6], 3.0, 3.0),
            (vec![0.0, 0.0, 1.0], 1e6, 1e6),
        ],
    );
    let p = primal(&lp);
    let d = dual(&lp);
    assert_eq!(
        p.status,
        Status::Optimal,
        "primal oracle must be Optimal on the wide-dynamic-range system",
    );
    assert_eq!(
        d.status,
        Status::Optimal,
        "dual must reach Optimal on the wide-dynamic-range system — a pivot-selection or \
         LU breakdown shows here as a wrong status or the stall cap (took {} of {STALL_CAP})",
        d.iters,
    );
    // Relative bands: the optimum is ~1e6, so an absolute 1e-6 tolerance is the wrong
    // bar (it would reject a genuinely correct point at this magnitude).
    assert_close_rel(
        d.objective,
        1_000_003.0,
        OPT_TOL,
        "wide-dynamic-range optimum via dual (proven unique solution x = (1, 2, 1e6))",
    );
    assert_close_rel(
        d.objective,
        p.objective,
        OPT_TOL,
        "dual vs primal (wide dynamic range)",
    );
    assert_feasible_and_consistent_rel(&lp, &d);
    assert!(
        d.iters < STALL_CAP,
        "dual hit the stall cap ({STALL_CAP}) on the wide-dynamic-range system — a \
         numerical breakdown, the primal solved it in {} pivots",
        p.iters,
    );
}
