//! **The reoptimize gate** — dual warm-start from a parent basis must (1) reach the
//! **same optimum** as a cold solve of the identical node bounds, (2) do it in **fewer pivots**,
//! and (3) **provably skip phase 1** on a dual-feasible parent basis, on public observables:
//! `phases.phase1.iters == 0` (cost-shift phase 1 is pivot-free) **and** `phases.primal2.iters == 0`
//! (no post-shift cleanup ran ⇒ the shift vector was zero ⇒ phase 1 was a true no-op). A stale
//! basis falls back inside the same call — correct answer, cleanup observable — never an error.
//!
//! The branching chain mimics the B&B hot path: solve the relaxation, tighten one variable's
//! bound (floor/ceil of its fractional value), warm-start the child from the parent's
//! `var_status`, recurse.

use einheit::lp::simplex::DualPhase1Mode;
use einheit::lp::simplex::PresolveMode;
use einheit::lp::{
    BasisStatus, Driver, Model, Options, Sense, Solution, Status, WarmStart, reoptimize, solve,
};
use einheit::model::ModelBuilder;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        // The gate compares the warm start's simplex effort against a cold solve of the same
        // node; presolve is orthogonal to that comparison, and since ADR 0072 (the certified
        // implied-bound layer and the layer-fed dual pin are the shipped presolve default) the
        // shipped presolve solves the two-row child outright (0 pivots), which the warm path
        // — which reoptimizes the raw model — cannot be measured against.
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// A small LP with a fractional optimum, the classic branching testbed:
/// max 5x + 4y  s.t.  6x + 4y <= 24,  x + 2y <= 6,  x, y in [0, 10].
/// LP optimum (3, 1.5), objective 21 — y is fractional.
fn branching_lp() -> Model {
    let mut b = ModelBuilder::new().named("REOPT_GATE");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("branching model is valid")
}

/// Cold-solve `lp` with `bounds` applied by mutating a copy — the reference arm.
fn cold_with_bounds(lp: &Model, bounds: &[(usize, f64, f64)], opts: &Options) -> Solution {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    solve(&node, opts)
}

#[test]
fn warm_child_matches_cold_and_skips_phase1() {
    let lp = branching_lp();
    let opts = dual_opts();

    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    assert!(
        (root.objective - 21.0).abs() < 1e-9,
        "root LP optimum is 21"
    );
    assert!(
        (root.x[1] - 1.5).abs() < 1e-9,
        "y is fractional at the root"
    );

    // Branch y <= 1 (the floor child).
    let child_bounds = [(1usize, 0.0, 1.0)];
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &child_bounds,
    };
    let warm_sol = reoptimize(&lp, &warm, &opts);
    let cold_sol = cold_with_bounds(&lp, &child_bounds, &opts);

    // (1) Same optimum as the cold reference.
    assert_eq!(warm_sol.status, Status::Optimal);
    assert_eq!(cold_sol.status, Status::Optimal);
    assert!(
        (warm_sol.objective - cold_sol.objective).abs() < 1e-9,
        "warm {} != cold {}",
        warm_sol.objective,
        cold_sol.objective
    );

    // (2) Fewer pivots than the cold solve of the same node.
    assert!(
        warm_sol.iters <= cold_sol.iters,
        "warm ({}) must not exceed cold ({}) on pivots",
        warm_sol.iters,
        cold_sol.iters
    );

    // (3) Phase 1 provably skipped: pivot-free cost-shift phase 1 AND no post-shift cleanup —
    // the parent's optimal basis stays dual-feasible under a pure bound tightening.
    assert_eq!(
        warm_sol.phases.phase1.iters, 0,
        "phase 1 ran pivots on the warm path"
    );
    assert_eq!(
        warm_sol.phases.primal2.iters, 0,
        "post-shift cleanup ran — phase 1 was not a no-op"
    );

    // Surface 3 round-trip: the child's own statement is complete and consistent.
    assert_eq!(warm_sol.var_status.len(), lp.num_cols() + lp.num_rows());
    let basics = warm_sol
        .var_status
        .iter()
        .filter(|s| **s == BasisStatus::Basic)
        .count();
    assert_eq!(basics, lp.num_rows());
}

#[test]
fn warm_chain_plunges_to_integrality() {
    // Plunge y <= 1, then x <= 3 — each child warm-started from its parent's statement,
    // each checked against the cold reference.
    let lp = branching_lp();
    let opts = dual_opts();

    let root = solve(&lp, &opts);
    let b1 = [(1usize, 0.0, 1.0)];
    let n1 = reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &b1,
        },
        &opts,
    );
    assert_eq!(n1.status, Status::Optimal);
    let c1 = cold_with_bounds(&lp, &b1, &opts);
    assert!((n1.objective - c1.objective).abs() < 1e-9);

    // Accumulated path-delta: y <= 1 AND x <= 3 (x goes fractional 10/3 at n1).
    assert!((n1.x[0] - 10.0 / 3.0).abs() < 1e-9, "x fractional at n1");
    let b2 = [(1usize, 0.0, 1.0), (0usize, 0.0, 3.0)];
    let n2 = reoptimize(
        &lp,
        &WarmStart {
            basis: &n1.var_status,
            bound_changes: &b2,
        },
        &opts,
    );
    assert_eq!(n2.status, Status::Optimal);
    let c2 = cold_with_bounds(&lp, &b2, &opts);
    assert!((n2.objective - c2.objective).abs() < 1e-9);
    // Integral now: x = 3, y = 1, obj 19.
    assert!((n2.objective - 19.0).abs() < 1e-9);
    assert_eq!(n2.phases.phase1.iters, 0);
    assert_eq!(n2.phases.primal2.iters, 0);
}

#[test]
fn infeasible_child_returns_farkas_ray() {
    // Branch into an empty box: 6x + 4y <= 24 with x, y >= 3.5 forced is infeasible
    // (6*3.5 + 4*3.5 = 35 > 24). Surface 4 on the warm path.
    let lp = branching_lp();
    let opts = dual_opts();
    let root = solve(&lp, &opts);

    let bad = [(0usize, 3.5, 10.0), (1usize, 3.5, 10.0)];
    let sol = reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &bad,
        },
        &opts,
    );
    assert_eq!(sol.status, Status::Infeasible);
    assert!(
        sol.farkas_ray.is_some(),
        "infeasible node must carry the dual ray"
    );
}

#[test]
fn stale_alien_basis_falls_back_not_errors() {
    // Hand reoptimize a deliberately terrible statement: everything-nonbasic-at-lower except the
    // logicals basic (the cold all-logical start, which is NOT the parent's optimum and is
    // generally dual-infeasible for this maximize model). It must still return the right answer.
    let lp = branching_lp();
    let opts = dual_opts();
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut alien = vec![BasisStatus::NonbasicLower; n];
    alien.extend(std::iter::repeat_n(BasisStatus::Basic, m));

    let bounds = [(1usize, 0.0, 1.0)];
    let sol = reoptimize(
        &lp,
        &WarmStart {
            basis: &alien,
            bound_changes: &bounds,
        },
        &opts,
    );
    let cold = cold_with_bounds(&lp, &bounds, &opts);
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective - cold.objective).abs() < 1e-9);
}

#[test]
fn rank_deficient_restore_is_abandoned_to_the_all_logical_start() {
    // A statement whose "basic" set cannot span: make the SAME structural column basic twice…
    // impossible per-variable; instead pick two structurals whose columns are linearly dependent.
    // Duplicate-column model: two identical columns both marked basic on a 2-row model — B is
    // singular; the restore must be abandoned to the all-logical start (never the exact
    // rank-completion repair, whose O(m³) elimination ran a 20k-row node to its cap) and the
    // solve must still conclude Optimal.
    let mut b = ModelBuilder::new().named("REOPT_SINGULAR");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 5.0);
    let y = b.add_var("y", 1.0, 0.0, 5.0); // identical column to x
    b.add_constraint("r1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
    b.add_constraint("r2", &[(x, 2.0), (y, 2.0)], f64::NEG_INFINITY, 9.0);
    let lp = b.build().expect("singular-restore model is valid");
    let opts = dual_opts();

    // x and y basic: their columns are parallel ⇒ rank 1 < m = 2 ⇒ singular restore.
    let alien = vec![
        BasisStatus::Basic,
        BasisStatus::Basic,
        BasisStatus::NonbasicLower,
        BasisStatus::NonbasicLower,
    ];
    let sol = reoptimize(
        &lp,
        &WarmStart {
            basis: &alien,
            bound_changes: &[],
        },
        &opts,
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "abandon then solve, never abort"
    );
    assert!(
        sol.warm_restart_abandoned,
        "the abandon must be observable on the warm path"
    );
    assert_eq!(
        sol.singular_repairs, 0,
        "the exact repair never runs on a restore"
    );
    let cold = solve(&lp, &opts);
    assert!((sol.objective - cold.objective).abs() < 1e-9);
}

/// The `DualPhase1Mode` selection in `opts` must not matter for the warm entry (it enters through the
/// cost-shift path regardless) — same answer under both selections.
#[test]
fn phase1_selection_is_irrelevant_on_warm_path() {
    let lp = branching_lp();
    let root = solve(&lp, &dual_opts());
    let bounds = [(1usize, 0.0, 1.0)];
    for phase1 in [DualPhase1Mode::BoundFlip, DualPhase1Mode::CostShift] {
        let opts = Options {
            driver: Driver::Dual,
            dual_phase1: phase1,
            ..Options::default()
        };
        let sol = reoptimize(
            &lp,
            &WarmStart {
                basis: &root.var_status,
                bound_changes: &bounds,
            },
            &opts,
        );
        assert_eq!(sol.status, Status::Optimal);
        assert!(
            (sol.objective - 62.0 / 3.0).abs() < 1e-9,
            "y<=1 child optimum is 62/3"
        );
    }
}
