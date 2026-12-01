//! End-to-end driver tests: whole most-fractional searches on tiny models with hand-proven optima, plus
//! the budget stops ([`mip::Options::time_limit`] / [`mip::Options::node_limit`]) and the pinned CLI
//! contract. The invariant under test everywhere: a status of `Optimal` is only ever a **proven**
//! optimum, and a budget stop is reported as itself — never as a false claim
//! (the time limit is a solver config parameter).

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary. LP relaxation is fractional (x=1, y=3/4,
/// obj 4.5); the MIP optimum is 3 at (1, 0) — the search must branch to prove it.
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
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
fn general_integer() -> Model {
    let mut b = ModelBuilder::new();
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
    // The root heuristics off too: whether one of them lands the optimum before the tree starts
    // depends on thread timing (the heuristics worker shares one core with the racer on a
    // one-core machine), and an incumbent at the optimum closes the root without a branch.
    // Coefficient strengthening off: it rewrites the knapsack's row to `x + y ≤ 1`, whose root
    // LP is integral.
    let opts = mip::Options {
        root_cuts: false,
        fix_propagate: false,
        pumps: vec![],
        heuristic_queue: false,
        closed_root: false,
        coefficient_strengthening: false,
        ..mip::Options::default()
    };
    let sol = mip::solve(
        &knapsack(),
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 3.0).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!(sol.gap, 0.0);
    assert!((sol.dual_bound - sol.objective).abs() < 1e-9);
    assert_integral(&sol.x);
    assert!(sol.nodes >= 2, "a fractional root must branch");
}

#[test]
fn general_integer_solves_to_proven_optimum() {
    let sol = mip::solve(
        &general_integer(),
        &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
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
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let lp = b.build().unwrap();

    let sol = mip::solve(
        &lp,
        &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 4.5).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!(sol.nodes, 1);
}

#[test]
fn integer_infeasible_is_proven_infeasible() {
    // 0.4 ≤ x ≤ 0.6 with x binary: LP-feasible (x = 0.5) but NO integer point exists — both
    // branch halves are empty domains, so the search must close the proof with no incumbent.
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    b.add_constraint("band", &[(x, 1.0)], 0.4, 0.6);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary];

    let sol = mip::solve(
        &lp,
        &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Infeasible);
    assert!(sol.x.is_empty());
}

#[test]
fn lp_infeasible_root_is_infeasible() {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 2.0, 5.0);
    b.add_constraint("cap", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];

    let sol = mip::solve(
        &lp,
        &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Infeasible);
}

#[test]
fn time_limit_stops_cleanly_and_never_claims_optimal() {
    // An expired budget must surface as TimeLimit — the internal config parameter
    // is due for a redesign, not a kill; whatever is reported alongside is the verified incumbent or NaN.
    let opts = mip::Options {
        time_limit: Some(1e-9),
        ..mip::Options::default()
    };
    let sol = mip::solve(
        &knapsack(),
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::TimeLimit);
    if !sol.objective.is_nan() {
        // Any incumbent reported at a budget stop is a real feasible point (3 is the optimum;
        // in a Maximize model every verified incumbent is ≤ it).
        assert!(sol.objective <= 3.0 + 1e-9);
        assert_integral(&sol.x);
    }
}

/// noswot's optimum (MIPLIB 3, a minimization).
const NOSWOT_OPTIMUM: f64 = -41.0;

/// A time limit that expires mid-search on a real model. noswot's incumbent is found in well
/// under a second and its bound does not close in seconds, so the budget stops a search that holds
/// an incumbent: the stop is `TimeLimit`, the incumbent re-verifies on the original model, it is
/// never better than the optimum, and the reported bound is never past it. The knapsack test
/// above stops before any search happens and cannot reach this branch.
#[test]
fn a_time_limit_mid_search_returns_a_verified_incumbent_and_an_honest_bound() {
    let Some(path) = crate::common::find_in_cache("node-lp-work", "noswot.mps") else {
        let note = "node-lp-work/noswot.mps not found in the test instance cache — run `cargo run \
                    -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let text = std::fs::read_to_string(&path).expect("read noswot");
    let lp = einheit::model::mps::parse_mps(&text).expect("noswot parses");
    let opts = mip::Options {
        time_limit: Some(3.0),
        ..mip::Options::default()
    };
    let sol = mip::solve(&lp, &opts);
    assert_eq!(
        sol.status,
        mip::Status::TimeLimit,
        "noswot is not proved in 3 s, so the budget must stop it; a proof here means this test \
         needs a harder model to keep reaching the mid-search stop"
    );
    assert!(
        sol.objective.is_finite(),
        "an incumbent is expected well inside the limit"
    );
    let verified = mip::incumbent::verify(&lp, &sol.x, 1e-6, 1e-6)
        .expect("the incumbent reported at a budget stop re-verifies on the original model");
    assert!(
        (verified.objective - sol.objective).abs() <= 1e-6 * (1.0 + sol.objective.abs()),
        "the reported objective is the incumbent's: {} against {}",
        sol.objective,
        verified.objective
    );
    assert!(
        sol.objective >= NOSWOT_OPTIMUM - 1e-6,
        "a minimization's incumbent is never below the optimum: {}",
        sol.objective
    );
    assert!(
        sol.dual_bound <= NOSWOT_OPTIMUM + 1e-6,
        "the bound never passes the optimum: {}",
        sol.dual_bound
    );
}

#[test]
fn node_limit_stops_cleanly_and_never_claims_optimal() {
    // The root closers off: with cuts or a root heuristic landing the optimum, the root can close
    // as Optimal before the cap is reached, depending on thread timing on a one-core machine.
    // Coefficient strengthening is one of them: it rewrites the knapsack's row to `x + y ≤ 1`,
    // the root LP is then the optimum, and on two cores the search reports it as Optimal, which
    // is true and is not what this test is about.
    let opts = mip::Options {
        node_limit: Some(1),
        root_cuts: false,
        fix_propagate: false,
        pumps: vec![],
        heuristic_queue: false,
        closed_root: false,
        coefficient_strengthening: false,
        ..mip::Options::default()
    };
    let sol = mip::solve(
        &knapsack(),
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::NodeLimit);
    assert_eq!(sol.nodes, 1, "the cap is exact: root only");
}

#[test]
fn no_time_limit_means_run_to_proof() {
    let opts = mip::Options {
        time_limit: None,
        ..mip::Options::default()
    };
    assert_eq!(
        mip::solve(
            &knapsack(),
            &opts
                .clone()
                .with_brancher(mip::BranchingRule::most_fractional())
        )
        .status,
        mip::Status::Optimal
    );
}

#[test]
fn unbounded_root_with_integer_point_is_proven_unbounded() {
    // max x, x ∈ [0, ∞) integer: the relaxation is unbounded AND x = 0 is integer-feasible, so
    // the zero-objective probe proves Unbounded (not a guess from the LP status alone).
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
    b.add_constraint("free", &[(x, 1.0)], 0.0, f64::INFINITY);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];

    let sol = mip::solve(
        &lp,
        &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Unbounded);
}

#[test]
fn unbounded_relaxation_without_integer_point_never_claims_unbounded() {
    // max x  s.t.  2x − 2y = 1,  x, y ≥ 0 integer. The LP is unbounded (x = y + ½ → ∞) but NO
    // integer point satisfies the row (x − y = ½) — the MIP is infeasible. Claiming Unbounded
    // here would be a wrong status, and so would a budget stop: plain branching never closes this
    // class (each branch spawns a deeper one), but the integer reasoning on the row proves it.
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", 0.0, 0.0, f64::INFINITY);
    b.add_constraint("half", &[(x, 2.0), (y, -2.0)], 1.0, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];

    let opts = mip::Options {
        node_limit: Some(500),
        ..mip::Options::default()
    };
    let sol = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_ne!(
        sol.status,
        mip::Status::Unbounded,
        "unproven Unbounded is a wrong claim"
    );
    // The row has no integer solution (its sides are not a multiple of the coefficients' gcd),
    // and the search proves that finitely: the honest answer is Infeasible, not a budget stop.
    assert_eq!(sol.status, mip::Status::Infeasible, "got {:?}", sol.status);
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
    // fixing off for the same reason too: its bounds close the proof first. Cutoff probing off
    // likewise: its probes prove the first incumbent optimal. Coefficient strengthening off
    // likewise: the rewritten row's root LP is the optimum.
    let one = mip::Options {
        workers: Some(1),
        propagation: false,
        root_cuts: false,
        reduced_cost_fixing: false,
        probing_cutoff: false,
        coefficient_strengthening: false,
        // No restart: the restart can prove this knapsack's incumbent optimal before the gap
        // stop cuts the tree off, and the test needs the stop.
        restart: false,
        ..mip::Options::default()
    };
    let exact = mip::solve(
        &knapsack(),
        &one.clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(exact.status, mip::Status::Optimal);

    let opts = mip::Options {
        mip_gap: 0.4,
        ..one.clone()
    };
    let sol = mip::solve(
        &knapsack(),
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    // Honest status: within-gap is reported as gaplimit, NEVER optimal (soul: says so plainly).
    assert_eq!(sol.status, mip::Status::GapLimit);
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
    // Propagation on, on the same knapsack under a 40% gap: the run may close the proof before
    // the gap stop fires. Either way the status must be honest — `GapLimit` with a residual
    // inside the limit, or `Optimal` at exactly the exact solve's optimum and a closed gap.
    let one = mip::Options {
        workers: Some(1),
        propagation: true,
        ..mip::Options::default()
    };
    let exact = mip::solve(
        &knapsack(),
        &one.clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(exact.status, mip::Status::Optimal);
    let sol = mip::solve(
        &knapsack(),
        &mip::Options {
            mip_gap: 0.4,
            ..one.clone()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    match sol.status {
        mip::Status::Optimal => {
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
        mip::Status::GapLimit => {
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
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 3.0);
    b.add_constraint("cap", &[(x, 1.0)], f64::NEG_INFINITY, 2.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];

    let opts = mip::Options {
        mip_gap: 0.5,
        ..mip::Options::default()
    };
    let sol = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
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
        let mut opts = mip::Options::default();
        opts.lp.max_iters = 0;
        // Presolve off: it solves these tiny models before any LP, and the premise is a root LP.
        opts.presolve = false;
        // Feasibility jump and Local-MIP off: each finds a point with no LP, and the premise is
        // that nothing does.
        opts.feasibility_jump = false;
        opts.local_mip = false;
        let sol = mip::solve(
            &lp,
            &opts
                .clone()
                .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Unknown);
        assert_eq!(sol.dual_bound, vacuous);
        assert!(sol.gap.is_infinite());
        assert!(sol.objective.is_nan());
    }
}

/// A piecewise-linear function chosen by segment, its point pinned near (−0.75, −3.1) by tight
/// bounds on `s.x` and `s.y`. On some platforms the presolve's aggregation postsolves the
/// presolved optimum to a point that breaks `from[p0,p1]` by 3.4·10⁻⁶, beyond the feasibility
/// tolerance, so the original model rejects it. The optimum is 0 either way.
const REJECTED_BY_POSTSOLVE: &str = r#"NAME          model
ROWS
 N  OBJ
 E  s.multiple_choice.one_segment
 G  s.multiple_choice.from[p0,p1]
 G  s.multiple_choice.from[p1,p2]
 G  s.multiple_choice.from[p2,p3]
 G  s.multiple_choice.from[p3,p4]
 L  s.multiple_choice.to[p0,p1]
 L  s.multiple_choice.to[p1,p2]
 L  s.multiple_choice.to[p2,p3]
 L  s.multiple_choice.to[p3,p4]
 E  s.multiple_choice.line[p0,p1]
 E  s.multiple_choice.line[p1,p2]
 E  s.multiple_choice.line[p2,p3]
 E  s.multiple_choice.line[p3,p4]
 E  s.multiple_choice.x
 E  s.multiple_choice.y
COLUMNS
    MARKER                 'MARKER'                 'INTORG'
    s.multiple_choice.pick[p0,p1]  s.multiple_choice.one_segment  1.00000000000000000e0
    s.multiple_choice.pick[p0,p1]  s.multiple_choice.from[p0,p1]  6.00000000000000000e0
    s.multiple_choice.pick[p0,p1]  s.multiple_choice.to[p0,p1]  5.00000000000000000e0
    s.multiple_choice.pick[p0,p1]  s.multiple_choice.line[p0,p1]  -1.00000000000000000e0
    s.multiple_choice.pick[p1,p2]  s.multiple_choice.one_segment  1.00000000000000000e0
    s.multiple_choice.pick[p1,p2]  s.multiple_choice.from[p1,p2]  5.00000000000000000e0
    s.multiple_choice.pick[p1,p2]  s.multiple_choice.to[p1,p2]  3.00000000000000000e0
    s.multiple_choice.pick[p1,p2]  s.multiple_choice.line[p1,p2]  2.30000000000000000e1
    s.multiple_choice.pick[p2,p3]  s.multiple_choice.one_segment  1.00000000000000000e0
    s.multiple_choice.pick[p2,p3]  s.multiple_choice.from[p2,p3]  3.00000000000000000e0
    s.multiple_choice.pick[p2,p3]  s.multiple_choice.to[p2,p3]  -2.00000000000000000e0
    s.multiple_choice.pick[p2,p3]  s.multiple_choice.line[p2,p3]  1.40000000000000000e1
    s.multiple_choice.pick[p3,p4]  s.multiple_choice.one_segment  1.00000000000000000e0
    s.multiple_choice.pick[p3,p4]  s.multiple_choice.from[p3,p4]  -2.00000000000000000e0
    s.multiple_choice.pick[p3,p4]  s.multiple_choice.to[p3,p4]  -6.00000000000000000e0
    s.multiple_choice.pick[p3,p4]  s.multiple_choice.line[p3,p4]  4.00000000000000000e0
    MARKER                 'MARKER'                 'INTEND'
    s.multiple_choice.x[p0,p1]  s.multiple_choice.from[p0,p1]  1.00000000000000000e0
    s.multiple_choice.x[p0,p1]  s.multiple_choice.to[p0,p1]  1.00000000000000000e0
    s.multiple_choice.x[p0,p1]  s.multiple_choice.x  -1.00000000000000000e0
    s.multiple_choice.x[p1,p2]  s.multiple_choice.from[p1,p2]  1.00000000000000000e0
    s.multiple_choice.x[p1,p2]  s.multiple_choice.to[p1,p2]  1.00000000000000000e0
    s.multiple_choice.x[p1,p2]  s.multiple_choice.line[p1,p2]  5.00000000000000000e0
    s.multiple_choice.x[p1,p2]  s.multiple_choice.x  -1.00000000000000000e0
    s.multiple_choice.x[p2,p3]  s.multiple_choice.from[p2,p3]  1.00000000000000000e0
    s.multiple_choice.x[p2,p3]  s.multiple_choice.to[p2,p3]  1.00000000000000000e0
    s.multiple_choice.x[p2,p3]  s.multiple_choice.line[p2,p3]  -2.00000000000000000e0
    s.multiple_choice.x[p2,p3]  s.multiple_choice.x  -1.00000000000000000e0
    s.multiple_choice.x[p3,p4]  s.multiple_choice.from[p3,p4]  1.00000000000000000e0
    s.multiple_choice.x[p3,p4]  s.multiple_choice.to[p3,p4]  1.00000000000000000e0
    s.multiple_choice.x[p3,p4]  s.multiple_choice.line[p3,p4]  2.00000000000000000e0
    s.multiple_choice.x[p3,p4]  s.multiple_choice.x  -1.00000000000000000e0
    s.multiple_choice.y[p0,p1]  s.multiple_choice.line[p0,p1]  1.00000000000000000e0
    s.multiple_choice.y[p0,p1]  s.multiple_choice.y  -1.00000000000000000e0
    s.multiple_choice.y[p1,p2]  s.multiple_choice.line[p1,p2]  2.00000000000000000e0
    s.multiple_choice.y[p1,p2]  s.multiple_choice.y  -1.00000000000000000e0
    s.multiple_choice.y[p2,p3]  s.multiple_choice.line[p2,p3]  5.00000000000000000e0
    s.multiple_choice.y[p2,p3]  s.multiple_choice.y  -1.00000000000000000e0
    s.multiple_choice.y[p3,p4]  s.multiple_choice.line[p3,p4]  4.00000000000000000e0
    s.multiple_choice.y[p3,p4]  s.multiple_choice.y  -1.00000000000000000e0
    s.x  s.multiple_choice.x  1.00000000000000000e0
    s.y  s.multiple_choice.y  1.00000000000000000e0
RHS
    RHS  s.multiple_choice.one_segment  1.00000000000000000e0
BOUNDS
 UP BND  s.multiple_choice.pick[p0,p1]  1.00000000000000000e0
 UP BND  s.multiple_choice.pick[p1,p2]  1.00000000000000000e0
 UP BND  s.multiple_choice.pick[p2,p3]  1.00000000000000000e0
 UP BND  s.multiple_choice.pick[p3,p4]  1.00000000000000000e0
 FR BND  s.multiple_choice.x[p0,p1]
 FR BND  s.multiple_choice.x[p1,p2]
 FR BND  s.multiple_choice.x[p2,p3]
 FR BND  s.multiple_choice.x[p3,p4]
 FR BND  s.multiple_choice.y[p0,p1]
 FR BND  s.multiple_choice.y[p1,p2]
 FR BND  s.multiple_choice.y[p2,p3]
 FR BND  s.multiple_choice.y[p3,p4]
 LO BND  s.x  -7.50000499994252334e-1
 UP BND  s.x  -7.49998499994252277e-1
 LO BND  s.y  -3.10000289999750089e0
 UP BND  s.y  -3.09999669999790095e0
ENDATA
"#;

#[test]
fn a_model_whose_postsolve_can_break_its_point_is_proven() {
    let lp = einheit::model::mps::parse_mps(REJECTED_BY_POSTSOLVE).unwrap();
    let sol = mip::solve(
        &lp,
        &mip::Options::default().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!(sol.objective.abs() < 1e-9, "got {}", sol.objective);
}

/// The substitution of `pick[p0,p1]` moves the constant 6 into the row `from[p0,p1]`. Under a row
/// tolerance that grew with the activity, the presolved model accepted a point that broke the
/// original row by `3.4e-6`, which the re-solve then carried onto the original. A row now holds
/// within the feasibility tolerance whatever its activity, so the presolved model refuses that
/// point itself: no candidate is rejected after postsolve, and the presolved search still proves
/// the optimum without falling back to the model as given.
#[test]
fn a_substitution_that_moves_a_constant_into_a_row_widens_no_tolerance() {
    let lp = einheit::model::mps::parse_mps(REJECTED_BY_POSTSOLVE).unwrap();
    let sol = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(1), // one racer: the search's points, and so the repair, are the same each run
            // No probing rounds and probing's own side budget: both reshape the model the search
            // runs on, and the test needs the search to meet the point the original rejects.
            implied_strengthening: mip::ImpliedStrengthening::Off,
            probing_budget: mip::probing::ProbeBudget::default(),
            ..mip::Options::default().with_brancher(mip::BranchingRule::most_fractional())
        },
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert_eq!(
        sol.postsolve_rejects, 0,
        "no point the presolved model accepts is rejected on the original"
    );
    assert!(sol.objective.abs() < 1e-9, "got {}", sol.objective);
}

/// A search whose time is already spent returns instead of panicking: every budget derived from
/// the time left is clamped at zero before it becomes a deadline. A sub-MIP the heuristics worker
/// started near the limit got a negative limit of its own, and its root cut loop panicked
/// converting it (neos-1171448 at the 60 s cap).
#[test]
fn a_spent_time_limit_ends_the_search_without_a_panic() {
    for lp in [knapsack(), general_integer()] {
        for racers in [1, 2] {
            let opts = mip::Options {
                time_limit: Some(-1.0),
                workers: Some(racers),
                ..mip::Options::default()
            };
            let sol = mip::solve(&lp, &opts);
            assert!(
                matches!(
                    sol.status,
                    mip::Status::TimeLimit | mip::Status::Unknown | mip::Status::Optimal
                ),
                "{:?}",
                sol.status
            );
        }
    }
}
