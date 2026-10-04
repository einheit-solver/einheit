//! End-to-end driver tests: whole `solve_mip` runs on tiny models with hand-proven optima, plus
//! the budget stops ([`MipOptions::time_limit`] / [`MipOptions::node_limit`]) and the pinned CLI
//! contract. The invariant under test everywhere: a status of `Optimal` is only ever a **proven**
//! optimum, and a budget stop is reported as itself — never as a false claim
//! (The MILP benchmarking methodology (the MILP counterpart of the LP benchmarking-methodology page; this specific page was never written) — covers never-over-prune correctness and racing to a proven optimum as the verdict.; the redesign: the time limit is a solver config parameter).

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
    // Root cuts off: the loop closes this knapsack's root, and the test is about branching.
    let opts = MipOptions {
        root_cuts: false,
        ..MipOptions::default()
    };
    let sol = solve_mip(&knapsack(), &opts);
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
    // An expired budget must surface as TimeLimit — the internal config parameter
    // is due for a redesign, not a kill; whatever is reported alongside is the verified incumbent or NaN.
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

#[test]
fn gap_limit_stops_early_with_honest_status_and_within_gap_incumbent() {
    // The gap limit. On the knapsack the exact proof must drain the frontier; a 40% gap
    // stops as soon as a verified incumbent is proven within 40% of the best open bound.
    // One racer: it checks the gap at every node, so the stop is seen on a tree this small.
    // Several racers check it every 64 of a racer's nodes and close this proof first
    // (`racing_fabric.rs` covers the gap stop under racing).
    // Propagation off: with it the knapsack's proof closes before a 40% gap stop can fire, and
    // this test is about the gap stop (the next test covers the gap limit with propagation on).
    // Root cuts off for the same reason: the loop closes the knapsack's root. Reduced-cost
    // fixing off for the same reason too: its bounds close the proof first.
    let one = MipOptions {
        racers: 1,
        propagation: false,
        root_cuts: false,
        reduced_cost_fixing: false,
        ..MipOptions::default()
    };
    let exact = solve_mip(&knapsack(), &one);
    assert_eq!(exact.status, MipStatus::Optimal);

    let opts = MipOptions {
        mip_gap: 0.4,
        ..one.clone()
    };
    let sol = solve_mip(&knapsack(), &opts);
    // Honest status: within-gap is reported as gaplimit, NEVER optimal (soul: says so plainly).
    assert_eq!(sol.status, MipStatus::GapLimit);
    // Non-vacuity: the gap stop actually cut work off the exact proof.
    assert!(
        sol.nodes < exact.nodes,
        "gap run took {} nodes, exact took {}",
        sol.nodes,
        exact.nodes
    );
    // The reported gap is the honest residual: positive (we did NOT close the proof) and within
    // the configured limit.
    assert!(
        sol.gap > 0.0,
        "gaplimit with a closed gap is an under-claim"
    );
    assert!(sol.gap <= 0.4 + 1e-12, "reported gap {} > limit", sol.gap);
    // Within-gap band of the true optimum — and never BETTER than it (maximize: never above).
    assert!(
        sol.objective <= exact.objective + 1e-9,
        "impossible: beats the optimum"
    );
    assert!(
        (exact.objective - sol.objective).abs() <= 0.4 * exact.objective.abs().max(1.0),
        "incumbent {} outside the 40% band of {}",
        sol.objective,
        exact.objective
    );
    // The dual bound is a real bound: at least as good as the incumbent (maximize: above it).
    assert!(sol.dual_bound >= sol.objective - 1e-9);
    assert_integral(&sol.x);
}

#[test]
fn a_gap_limit_with_propagation_reports_gaplimit_or_the_proven_optimum() {
    // The default, propagation on, on the same knapsack under a 40% gap: the run may close the
    // proof before the gap stop fires. Either way the status must be honest — `GapLimit` with a
    // residual inside the limit, or `Optimal` at exactly the exact solve's optimum and a closed gap.
    let one = MipOptions {
        racers: 1,
        ..MipOptions::default()
    };
    assert!(one.propagation, "this test reads the default");
    let exact = solve_mip(&knapsack(), &one);
    assert_eq!(exact.status, MipStatus::Optimal);
    let sol = solve_mip(
        &knapsack(),
        &MipOptions {
            mip_gap: 0.4,
            ..one.clone()
        },
    );
    match sol.status {
        MipStatus::Optimal => {
            assert!(
                (sol.objective - exact.objective).abs() <= 1e-9,
                "optimal {} is not the optimum {}",
                sol.objective,
                exact.objective
            );
            assert!(
                sol.gap.abs() <= 1e-9,
                "optimal with an open gap {}",
                sol.gap
            );
        }
        MipStatus::GapLimit => {
            assert!(sol.gap > 0.0 && sol.gap <= 0.4 + 1e-12, "gap {}", sol.gap);
            assert!(sol.objective <= exact.objective + 1e-9);
        }
        other => panic!("unexpected status {other:?}"),
    }
    assert_integral(&sol.x);
}

#[test]
fn gap_limit_never_under_claims_a_closed_proof() {
    // Root LP integral => the proof closes at the root: even a loose gap limit must report the
    // exact Optimal, never a weaker gaplimit (the stop only fires while open nodes remain).
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 3.0);
    b.add_constraint("cap", &[(x, 1.0)], f64::NEG_INFINITY, 2.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];

    let opts = MipOptions {
        mip_gap: 0.5,
        ..MipOptions::default()
    };
    let sol = solve_mip(&lp, &opts);
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!((sol.objective - 2.0).abs() < 1e-9);
    assert_eq!(sol.gap, 0.0);
}

#[test]
fn a_root_lp_that_stops_early_claims_no_bound() {
    // An iteration cap of 0 stops the root LP before it concludes. Nothing is proven, so the
    // reported bound must be the vacuous one (+inf for a maximize model, -inf for a minimize
    // one), never the bound of an empty tree, which would claim no feasible point exists.
    for (lp, vacuous) in [
        (knapsack(), f64::INFINITY),
        (general_integer(), f64::NEG_INFINITY),
    ] {
        let mut opts = MipOptions::default();
        opts.lp.max_iters = 0;
        // Presolve off: it solves these tiny models before any LP, and the premise is a root LP.
        opts.presolve = false;
        let sol = solve_mip(&lp, &opts);
        assert_eq!(sol.status, MipStatus::Unknown);
        assert_eq!(sol.dual_bound, vacuous);
        assert!(sol.gap.is_infinite());
        assert!(sol.objective.is_nan());
    }
}
