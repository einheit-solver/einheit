//! Lever gate for the fleet pseudocost table: sharing one table between racers reshapes the
//! search, never the answer. With one racer the fleet table and the racer table walk the same
//! tree bit for bit; with several, every repeated run proves the single racer's optimum.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;

use einheit::model::ModelBuilder;

/// A 6-var general-integer model that needs a real tree: min −(5a+4b+3c+7d+2e+6f) s.t. two
/// overlapping capacity rows, vars in [0, 3].
fn deeper() -> Model {
    let mut b = ModelBuilder::new();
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
fn multi_knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let mut seed: u64 = 0x2516;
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

/// einheit's own rule `name` with its statistics table `table` (`racer` or `fleet`).
fn rule(name: &str, table: &str) -> mip::BranchingRule {
    mip::BranchingRule::builtin(name, &[("table", table)]).unwrap()
}

fn opts(racers: usize) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        // The dual-simplex root: one racer's trees are compared exactly, and a raced root can take
        // either method's basis.
        root_lp: mip::RootLp::Dual,
        ..mip::Options::default()
    }
}

/// Nodes, iterations, child LPs and the objective's bits of one solve.
fn trace(lp: &Model, racers: usize, rule: mip::BranchingRule) -> (u64, u64, u64, u64, mip::Status) {
    let s = mip::solve(lp, &opts(racers).with_brancher(rule));
    (
        s.nodes,
        s.lp_iters,
        s.sb_probes,
        s.objective.to_bits(),
        s.status,
    )
}

#[test]
fn one_racer_walks_the_same_tree_on_either_table() {
    // One racer: one writer, the same arithmetic in the same order.
    for lp in [deeper(), multi_knapsack()] {
        assert_eq!(
            trace(&lp, 1, rule("pseudocost", "racer")),
            trace(&lp, 1, rule("pseudocost", "fleet"))
        );
        assert_eq!(
            trace(&lp, 1, rule("reliability", "racer")),
            trace(&lp, 1, rule("reliability", "fleet"))
        );
    }
}

#[test]
fn every_raced_run_on_a_fleet_table_proves_the_optimum() {
    for lp in [deeper(), multi_knapsack()] {
        let optimum = mip::solve(
            &lp,
            &opts(1).with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        )
        .objective;
        for racers in [2, 4, 8] {
            for run in 0..3 {
                for sol in [
                    mip::solve(
                        &lp,
                        &opts(racers)
                            .with_brancher(mip::BranchingRule::builtin("pseudocost", &[]).unwrap()),
                    ),
                    mip::solve(
                        &lp,
                        &opts(racers).with_brancher(
                            mip::BranchingRule::builtin("reliability", &[]).unwrap(),
                        ),
                    ),
                ] {
                    assert_eq!(
                        sol.status,
                        mip::Status::Optimal,
                        "{racers} racers, run {run}"
                    );
                    assert!(
                        (sol.objective - optimum).abs() < 1e-9,
                        "{racers} racers, run {run}: {} against {optimum}",
                        sol.objective
                    );
                }
            }
        }
    }
}
