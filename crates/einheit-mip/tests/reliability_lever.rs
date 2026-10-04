//! Lever gate for reliability branching (Achterberg, Koch & Martin 2005): a branching rule
//! reshapes the tree, never the answer. Arm 1 is the same-optimum oracle against the pseudocost
//! carry, at one racer and at four; arm 2 proves the lever fired — child LPs were solved, and
//! their gains reached the pseudocosts through the rule, not the driver's observe hook alone.
//! Determinism at one racer rides along.

use einheit_lp::{Lp, LpBuilder, Sense, VarType};
use einheit_mip::{MipOptions, MipStatus, Pseudocost, Reliability, solve_mip_with};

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

fn opts(racers: usize) -> MipOptions {
    MipOptions {
        racers,
        // Fix-and-propagate off: it proves these tiny models at the root, and the tests count
        // what branching does with probed children.
        fix_propagate: false,
        // Propagation off: these models are small enough that root propagation fixes them before
        // any branching, and the tests count what branching does with probed children.
        propagation: false,
        // Presolve off: it reduces these models before branching, for the same reason.
        presolve: false,
        // Root cuts off: the loop closes these roots before any branching, for the same reason.
        root_cuts: false,
        // Probing off: it fixes these one-column models before any branching, for the same reason.
        probing_race: false,
        ..MipOptions::default()
    }
}

#[test]
fn same_optimum_oracle_vs_the_carry() {
    for lp in [knapsack(), deeper(), multi_knapsack()] {
        let carry = solve_mip_with(&lp, &opts(1), Pseudocost::default());
        assert_eq!(carry.status, MipStatus::Optimal);
        for racers in [1, 4] {
            let rel = solve_mip_with(&lp, &opts(racers), Reliability::default());
            assert_eq!(rel.status, MipStatus::Optimal, "{racers} racers");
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
fn strong_branching_fires_and_seeds_the_pseudocosts() {
    // One racer and a lent brancher: its own count of child LPs is the search's.
    let lp = multi_knapsack();
    let mut rel = Reliability::default();
    let sol = solve_mip_with(&lp, &opts(1), &mut rel);
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!(sol.sb_probes > 0, "no child LP was solved to branch");
    assert_eq!(sol.sb_probes, rel.probes());
    assert!(sol.sb_iters <= sol.lp_iters);
    // Every probe pair seeds two observations; the nodes' own children add theirs.
    assert!(rel.pseudocost().observations() >= sol.sb_probes / 2);
    let pc = solve_mip_with(&lp, &opts(1), Pseudocost::default());
    assert_eq!(pc.sb_probes, 0);
    assert_ne!(
        (sol.nodes, sol.lp_iters),
        (pc.nodes, pc.lp_iters),
        "reliability walked the pseudocost carry's tree exactly"
    );
}

#[test]
fn deterministic_run_to_run() {
    // One racer: identical trees, identical bits.
    let lp = multi_knapsack();
    let a = solve_mip_with(&lp, &opts(1), Reliability::default());
    let b = solve_mip_with(&lp, &opts(1), Reliability::default());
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
    let rel = solve_mip_with(&lp, &opts(1), Reliability::default());
    let pc = solve_mip_with(&lp, &opts(1), Pseudocost::default());
    assert_eq!(
        (rel.status, pc.status),
        (MipStatus::Optimal, MipStatus::Optimal)
    );
    assert!((rel.objective - pc.objective).abs() < 1e-9);
    assert_eq!((rel.nodes, pc.nodes), (2, 3));

    // Both children infeasible: the root is pruned, and infeasibility is proven at one node.
    // `2x = 1` is also a parity contradiction; the parity check is off so the search proves it.
    let lp = both_children_infeasible();
    let search = MipOptions {
        parity: false,
        ..opts(1)
    };
    let rel = solve_mip_with(&lp, &search, Reliability::default());
    let pc = solve_mip_with(&lp, &search, Pseudocost::default());
    assert_eq!(
        (rel.status, pc.status),
        (MipStatus::Infeasible, MipStatus::Infeasible)
    );
    assert_eq!((rel.nodes, pc.nodes), (1, 3));
}

#[test]
fn a_binding_budget_keeps_the_optimum_and_skips_candidates() {
    // A quotient small enough to bind on the multi-knapsack's tree: strong branching below the
    // root runs out, and the unreliable candidates it skips keep their pseudocost scores.
    const TIGHT: f64 = 0.05;
    for lp in [knapsack(), deeper(), multi_knapsack()] {
        let carry = solve_mip_with(&lp, &opts(1), Pseudocost::default());
        for racers in [1, 4] {
            let rel = solve_mip_with(
                &lp,
                &opts(racers),
                Reliability::default().with_budget(TIGHT),
            );
            assert_eq!(rel.status, MipStatus::Optimal, "{racers} racers");
            assert!(
                (rel.objective - carry.objective).abs() < 1e-9,
                "{racers} racers: the budget changed the answer: {} vs {}",
                rel.objective,
                carry.objective
            );
        }
    }
    let lp = multi_knapsack();
    let free = solve_mip_with(&lp, &opts(1), Reliability::default());
    let tight = solve_mip_with(&lp, &opts(1), Reliability::default().with_budget(TIGHT));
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
    let free = solve_mip_with(&lp, &opts(1), Reliability::default());
    let loose = solve_mip_with(&lp, &opts(1), Reliability::default().with_budget(1e12));
    assert_eq!(loose.sb_budget_skips, 0);
    assert_eq!(free.objective.to_bits(), loose.objective.to_bits());
    assert_eq!(
        (free.nodes, free.lp_iters, free.sb_probes),
        (loose.nodes, loose.lp_iters, loose.sb_probes)
    );
}
