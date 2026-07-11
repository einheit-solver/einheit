//! End-to-end driver tests: whole `solve_mip` runs on tiny models with hand-proven optima, plus
//! the budget stops ([`MipOptions::time_limit`] / [`MipOptions::node_limit`]) and the pinned CLI
//! contract. The invariant under test everywhere: a status of `Optimal` is only ever a **proven**
//! optimum, and a budget stop is reported as itself — never as a false claim
//! ([[milp-methodology]]; the #952 redesign: the time limit is a solver config parameter).

use einheit_lp::{Lp, LpBuilder, Sense, VarType};
use einheit_mip::{MipOptions, MipStatus, solve_mip};

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary. LP relaxation is fractional (x=1, y=3/4,
/// obj 4.5); the MIP optimum is 3 at (1, 0) — the search must branch to prove it.
fn knapsack() -> Lp {
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// min −x − 2y  s.t.  x + y ≤ 3.5,  x, y ∈ [0, 3] integer. LP relaxation fractional
/// (y=3, x=0.5, obj −6.5); MIP optimum −6 at (0, 3) — the day-one general-integer case.
fn general_integer() -> Lp {
    let mut b = LpBuilder::new();
    let x = b.add_var("x", -1.0, 0.0, 3.0);
    let y = b.add_var("y", -2.0, 0.0, 3.0);
    b.add_constraint("cap", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 3.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    lp
}

fn assert_integral(x: &[f64]) {
    for (j, v) in x.iter().enumerate() {
        assert!(
            (v - v.round()).abs() < 1e-9,
            "x[{j}] = {v} is not integral in a reported incumbent"
        );
    }
}

#[test]
fn binary_knapsack_solves_to_proven_optimum() {
    let sol = solve_mip(&knapsack(), &MipOptions::default());
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!((sol.objective - 3.0).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!(sol.gap, 0.0);
    assert!((sol.dual_bound - sol.objective).abs() < 1e-9);
    assert_integral(&sol.x);
    assert!(sol.nodes >= 2, "a fractional root must branch");
}

#[test]
fn general_integer_solves_to_proven_optimum() {
    let sol = solve_mip(&general_integer(), &MipOptions::default());
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!(
        (sol.objective - (-6.0)).abs() < 1e-9,
        "got {}",
        sol.objective
    );
    assert_integral(&sol.x);
}

#[test]
fn pure_lp_is_solved_as_its_own_relaxation() {
    // No integer columns: the model IS its relaxation — one node, the LP optimum verbatim.
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let lp = b.build().unwrap();

    let sol = solve_mip(&lp, &MipOptions::default());
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!((sol.objective - 4.5).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!(sol.nodes, 1);
}

#[test]
fn integer_infeasible_is_proven_infeasible() {
    // 0.4 ≤ x ≤ 0.6 with x binary: LP-feasible (x = 0.5) but NO integer point exists — both
    // branch halves are empty domains, so the search must close the proof with no incumbent.
    let mut b = LpBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    b.add_constraint("band", &[(x, 1.0)], 0.4, 0.6);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary];

    let sol = solve_mip(&lp, &MipOptions::default());
    assert_eq!(sol.status, MipStatus::Infeasible);
    assert!(sol.x.is_empty());
}

#[test]
fn lp_infeasible_root_is_infeasible() {
    let mut b = LpBuilder::new();
    let x = b.add_var("x", 1.0, 2.0, 5.0);
    b.add_constraint("cap", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];

    let sol = solve_mip(&lp, &MipOptions::default());
    assert_eq!(sol.status, MipStatus::Infeasible);
}

#[test]
fn time_limit_stops_cleanly_and_never_claims_optimal() {
    // An expired budget must surface as TimeLimit — the internal config parameter (#952
    // redesign), not a kill; whatever is reported alongside is the verified incumbent or NaN.
    let opts = MipOptions {
        time_limit: Some(1e-9),
        ..MipOptions::default()
    };
    let sol = solve_mip(&knapsack(), &opts);
    assert_eq!(sol.status, MipStatus::TimeLimit);
    if !sol.objective.is_nan() {
        // Any incumbent reported at a budget stop is a real feasible point (3 is the optimum;
        // in a Maximize model every verified incumbent is ≤ it).
        assert!(sol.objective <= 3.0 + 1e-9);
        assert_integral(&sol.x);
    }
}

#[test]
fn node_limit_stops_cleanly_and_never_claims_optimal() {
    let opts = MipOptions {
        node_limit: Some(1),
        ..MipOptions::default()
    };
    let sol = solve_mip(&knapsack(), &opts);
    assert_eq!(sol.status, MipStatus::NodeLimit);
    assert_eq!(sol.nodes, 1, "the cap is exact: root only");
}

#[test]
fn no_time_limit_means_run_to_proof() {
    let opts = MipOptions {
        time_limit: None,
        ..MipOptions::default()
    };
    assert_eq!(solve_mip(&knapsack(), &opts).status, MipStatus::Optimal);
}

#[test]
fn unbounded_root_with_integer_point_is_proven_unbounded() {
    // max x, x ∈ [0, ∞) integer: the relaxation is unbounded AND x = 0 is integer-feasible, so
    // the zero-objective probe proves Unbounded (not a guess from the LP status alone).
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
    b.add_constraint("free", &[(x, 1.0)], 0.0, f64::INFINITY);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];

    let sol = solve_mip(&lp, &MipOptions::default());
    assert_eq!(sol.status, MipStatus::Unbounded);
}

#[test]
fn unbounded_relaxation_without_integer_point_never_claims_unbounded() {
    // max x  s.t.  2x − 2y = 1,  x, y ≥ 0 integer. The LP is unbounded (x = y + ½ → ∞) but NO
    // integer point satisfies the row (x − y = ½) — the MIP is infeasible. Claiming Unbounded
    // here would be a wrong status; under a node budget the probe must stop honestly instead
    // (the feasibility tree on this class never closes — each branch spawns a deeper one).
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", 0.0, 0.0, f64::INFINITY);
    b.add_constraint("half", &[(x, 2.0), (y, -2.0)], 1.0, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];

    let opts = MipOptions {
        node_limit: Some(500),
        ..MipOptions::default()
    };
    let sol = solve_mip(&lp, &opts);
    assert_ne!(
        sol.status,
        MipStatus::Unbounded,
        "unproven Unbounded is a wrong claim"
    );
    assert_ne!(sol.status, MipStatus::Optimal);
    // Infeasible would be a CORRECT proof if the probe closes; a budget stop is the honest floor.
    assert!(
        matches!(
            sol.status,
            MipStatus::Infeasible
                | MipStatus::NodeLimit
                | MipStatus::TimeLimit
                | MipStatus::Unknown
        ),
        "got {:?}",
        sol.status
    );
}
