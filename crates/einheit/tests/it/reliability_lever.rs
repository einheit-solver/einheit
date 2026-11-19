//! Lever gate for reliability branching (Achterberg, Koch & Martin 2005): a branching rule
//! reshapes the tree, never the answer. Arm 1 is the same-optimum oracle against the pseudocost
//! carry, at one racer and at four; arm 2 proves the lever fired — child LPs were solved, and
//! their gains reached the pseudocosts through the rule, not the driver's observe hook alone.
//! Determinism at one racer rides along.

#![cfg(feature = "mip")]

use einheit::lp::{Lp, Sense, VarType};
use einheit::mip;
use einheit::model::LpBuilder;

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — optimum 3 at (1, 0).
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

/// A 6-var general-integer model that needs a real tree: min −(5a+4b+3c+7d+2e+6f) s.t. two
/// overlapping capacity rows, vars in [0, 3].
fn deeper() -> Lp {
    let mut b = LpBuilder::new();
    let obj = [5.0, 4.0, 3.0, 7.0, 2.0, 6.0];
    let w1 = [3.0, 2.0, 4.0, 5.0, 1.0, 3.0];
    let w2 = [1.0, 3.0, 2.0, 4.0, 2.0, 5.0];
    let cols: Vec<_> = obj
        .iter()
        .enumerate()
        .map(|(i, &c)| b.add_var(format!("v{i}"), -c, 0.0, 3.0))
        .collect();
    let r1: Vec<_> = (0..6).map(|i| (cols[i], w1[i])).collect();
    let r2: Vec<_> = (0..6).map(|i| (cols[i], w2[i])).collect();
    b.add_constraint("c1", &r1, f64::NEG_INFINITY, 11.5);
    b.add_constraint("c2", &r2, f64::NEG_INFINITY, 9.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 6];
    lp
}

/// A 40-item, 4-row 0/1 multi-knapsack with pseudo-random weights: a tree of hundreds of nodes.
fn multi_knapsack() -> Lp {
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let mut seed: u64 = 0x1052;
    let mut next = |lo: u64, span: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (lo + (seed >> 33) % span) as f64
    };
    let n = 40;
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), next(10, 90), 0.0, 1.0))
        .collect();
    for i in 0..4 {
        let row: Vec<_> = vars.iter().map(|&v| (v, next(5, 60))).collect();
        let cap = 0.4 * row.iter().map(|&(_, w)| w).sum::<f64>();
        b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// Reliability branching on per-racer tables, with the strong-branching budget `quotient`.
fn budgeted(quotient: f64) -> mip::BranchingRule {
    let quotient = quotient.to_string();
    mip::BranchingRule::builtin(
        "reliability",
        &[("table", "racer"), ("sb_budget", quotient.as_str())],
    )
    .unwrap()
}

fn opts(racers: usize) -> mip::Options {
    mip::Options {
        racers,
        // The dual-simplex root: the tree is compared exactly, and a raced root can take either
        // method's basis.
        root_lp: mip::RootLp::Dual,
        // Fix-and-propagate off: it proves these tiny models at the root, and the tests count
        // what branching does with probed children.
        fix_propagate: false,
        // The pump off too: on by default, it would supply a root point.
        pumps: vec![],
        // Propagation off: these models are small enough that root propagation fixes them before
        // any branching, and the tests count what branching does with probed children.
        propagation: false,
        // No heuristics queue on a lone racer: its jobs find these tiny models' points and
        // prune before branching does, and the tests count what branching does.
        heur_one_racer: false,
        // Presolve off: it reduces these models before branching, for the same reason.
        presolve: false,
        // Root cuts off: the loop closes these roots before any branching, for the same reason.
        root_cuts: false,
        // Probing off: it fixes these one-column models before any branching, for the same reason.
        probing_race: false,
        // The closed-root phase off: with no root point it finds these models' optima, and its
        // loop runs to a deadline, so node and iteration counts would vary run to run.
        closed_root: false,
        // Coefficient strengthening off: it tightens these one-row models until the root LP is
        // integral, and the tests count what branching does with probed children.
        coefficient_strengthening: false,
        ..mip::Options::default()
    }
}

#[test]
fn same_optimum_oracle_vs_the_carry() {
    for lp in [knapsack(), deeper(), multi_knapsack()] {
        let carry = mip::solve(
            &lp,
            &opts(1).with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        );
        assert_eq!(carry.status, mip::Status::Optimal);
        for racers in [1, 4] {
            let rel = mip::solve(
                &lp,
                &opts(racers).with_brancher(
                    mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
                ),
            );
            assert_eq!(rel.status, mip::Status::Optimal, "{racers} racers");
            assert!(
                (rel.objective - carry.objective).abs() < 1e-9,
                "{racers} racers: reliability changed the answer: {} vs {}",
                rel.objective,
                carry.objective
            );
        }
    }
}

#[test]
fn deterministic_run_to_run() {
    // One racer: identical trees, identical bits.
    let lp = multi_knapsack();
    let a = mip::solve(
        &lp,
        &opts(1).with_brancher(
            mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
        ),
    );
    let b = mip::solve(
        &lp,
        &opts(1).with_brancher(
            mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
        ),
    );
    assert_eq!(a.objective.to_bits(), b.objective.to_bits());
    assert_eq!(
        (a.nodes, a.lp_iters, a.sb_probes),
        (b.nodes, b.lp_iters, b.sb_probes)
    );
}

/// min −x s.t. 2x ≤ 1.2, x ∈ {0, 1}: the root sits at x = 0.6, and its up child is infeasible.
fn up_child_infeasible() -> Lp {
    let mut b = LpBuilder::new();
    let x = b.add_var("x", -1.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 2.0)], f64::NEG_INFINITY, 1.2);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];
    lp
}

/// 2x = 1, x ∈ {0, 1}: the root sits at x = ½, and both children are infeasible.
fn both_children_infeasible() -> Lp {
    let mut b = LpBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    b.add_constraint("half", &[(x, 2.0)], 1.0, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];
    lp
}

#[test]
fn probed_children_that_hold_nothing_are_never_created() {
    // An infeasible child found by strong branching is not created: the root keeps its one
    // feasible child (2 nodes), where pseudocost branches both ways (3).
    let lp = up_child_infeasible();
    let rel = mip::solve(
        &lp,
        &opts(1).with_brancher(
            mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
        ),
    );
    let pc = mip::solve(
        &lp,
        &opts(1).with_brancher(
            mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
        ),
    );
    assert_eq!(
        (rel.status, pc.status),
        (mip::Status::Optimal, mip::Status::Optimal)
    );
    assert!((rel.objective - pc.objective).abs() < 1e-9);
    assert_eq!((rel.nodes, pc.nodes), (2, 3));

    // Both children infeasible: the root is pruned, and infeasibility is proven at one node.
    // `2x = 1` is also a parity contradiction; the parity check is off so the search proves it.
    let lp = both_children_infeasible();
    let search = mip::Options {
        parity: false,
        ..opts(1)
    };
    let rel = mip::solve(
        &lp,
        &search.clone().with_brancher(
            mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
        ),
    );
    let pc = mip::solve(
        &lp,
        &search.clone().with_brancher(
            mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
        ),
    );
    assert_eq!(
        (rel.status, pc.status),
        (mip::Status::Infeasible, mip::Status::Infeasible)
    );
    assert_eq!((rel.nodes, pc.nodes), (1, 3));
}

#[test]
fn a_binding_budget_keeps_the_optimum_and_skips_candidates() {
    // A quotient small enough to bind on the multi-knapsack's tree: strong branching below the
    // root runs out, and the unreliable candidates it skips keep their pseudocost scores.
    const TIGHT: f64 = 0.05;
    for lp in [knapsack(), deeper(), multi_knapsack()] {
        let carry = mip::solve(
            &lp,
            &opts(1).with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        );
        for racers in [1, 4] {
            let rel = mip::solve(&lp, &opts(racers).with_brancher(budgeted(TIGHT)));
            assert_eq!(rel.status, mip::Status::Optimal, "{racers} racers");
            assert!(
                (rel.objective - carry.objective).abs() < 1e-9,
                "{racers} racers: the budget changed the answer: {} vs {}",
                rel.objective,
                carry.objective
            );
        }
    }
    let lp = multi_knapsack();
    let free = mip::solve(
        &lp,
        &opts(1).with_brancher(
            mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
        ),
    );
    let tight = mip::solve(&lp, &opts(1).with_brancher(budgeted(TIGHT)));
    assert_eq!(free.sb_budget_skips, 0, "no budget, nothing skipped");
    assert!(tight.sb_budget_skips > 0, "the budget never bound");
    assert!(
        tight.sb_iters < free.sb_iters,
        "a binding budget spent no less on strong branching: {} vs {}",
        tight.sb_iters,
        free.sb_iters
    );
}

#[test]
fn a_budget_that_never_binds_walks_the_unbudgeted_tree() {
    // One racer: a quotient no search can spend decides every node as no budget does.
    let lp = multi_knapsack();
    let free = mip::solve(
        &lp,
        &opts(1).with_brancher(
            mip::BranchingRule::builtin("reliability", &[("table", "racer")]).unwrap(),
        ),
    );
    let loose = mip::solve(&lp, &opts(1).with_brancher(budgeted(1e12)));
    assert_eq!(loose.sb_budget_skips, 0);
    assert_eq!(free.objective.to_bits(), loose.objective.to_bits());
    assert_eq!(
        (free.nodes, free.lp_iters, free.sb_probes),
        (loose.nodes, loose.lp_iters, loose.sb_probes)
    );
}
