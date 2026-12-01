//! The racing fabric's correctness certificate: several racers on one search.
//!
//! A race is nondeterministic — which racer finds what, and when, varies from run to run — so the
//! bar is the same answer on **every** run: repeated solves at 2, 4 and 8 racers must prove the
//! optimum a single racer proves, with a reported point that verifies on the model. Beside it:
//! the race terminates (no lost nodes, no hang), a budget stop still reports a sound bound, and
//! the racers really shared work (`donations > 0`), so the certificate is not one racer doing
//! everything.

#![cfg(feature = "mip")]

use std::sync::{Arc, Mutex};

use einheit::lp::{Model, Observer, SearchEvent, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// The most nodes two racers solve after the first incumbent before they stop on a gap it closed:
/// each finishes the node in hand and reads the gap at its next loop top, with room for a racer
/// that a slow runner leaves mid-node.
const AFTER_THE_FIRST_INCUMBENT: u64 = 8;

/// A correlated multi-dimensional 0-1 knapsack from a fixed-seed LCG: `n` binaries, `m` capacity
/// rows at half the row weight, each profit the first row's weight plus 10. Correlation makes the
/// LP bound weak, so a proof takes thousands of nodes and idle racers get fed.
fn knapsack(n: usize, m: usize, seed: u64) -> Model {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % 97 + 3
    };
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    #[allow(clippy::cast_precision_loss)]
    let w: Vec<Vec<f64>> = (0..m)
        .map(|_| (0..n).map(|_| next() as f64).collect())
        .collect();
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), w[0][j] + 10.0, 0.0, 1.0))
        .collect();
    for (i, wi) in w.iter().enumerate() {
        let row: Vec<_> = vars.iter().zip(wi).map(|(&v, &c)| (v, c)).collect();
        let cap = row.iter().map(|(_, w)| w).sum::<f64>() / 2.0;
        b.add_constraint(format!("cap{i}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// `x` is integral and satisfies every row and bound of `lp`, and scores `objective`.
fn assert_verifies(lp: &Model, x: &[f64], objective: f64) {
    assert_eq!(x.len(), lp.num_cols());
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        assert!((v - v.round()).abs() < 1e-9, "x[{j}] = {v} not integral");
        assert!(v >= lp.col_lower[j] - 1e-9 && v <= lp.col_upper[j] + 1e-9);
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    for (i, &a) in act.iter().enumerate() {
        assert!(a <= lp.row_upper[i] + 1e-6 && a >= lp.row_lower[i] - 1e-6);
    }
    let obj: f64 = lp.obj.iter().zip(x).map(|(c, v)| c * v).sum();
    assert!(
        (obj - objective).abs() < 1e-6,
        "point scores {obj}, reported {objective}"
    );
}

fn opts(racers: usize) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        // Local-MIP off: these tests need trees large enough for the racers to share nodes, and
        // its early optimum lets the lead close a knapsack's tree before any racer is handed one.
        local_mip: false,
        ..mip::Options::default()
    }
}

/// Solve `lp` once with one racer, then `repeats` times at each racer count, and demand the same
/// proven optimum every time. Returns the donations summed over the raced runs.
fn same_optimum_every_run(lp: &Model, rule: &mip::BranchingRule, repeats: usize) -> u64 {
    let base = mip::solve(lp, &opts(1).with_brancher(rule.clone()));
    assert_eq!(base.status, mip::Status::Optimal);
    assert_eq!(base.racers, 1);
    assert_eq!(base.donations, 0);
    let mut donations = 0;
    for racers in [2, 4, 8] {
        for run in 0..repeats {
            let sol = mip::solve(lp, &opts(racers).with_brancher(rule.clone()));
            assert_eq!(
                sol.status,
                mip::Status::Optimal,
                "{racers} racers, run {run}"
            );
            // A heuristics worker of its own, when the queue has one, takes a racer's thread.
            assert_eq!(sol.racers + usize::from(sol.heur_worker), racers);
            assert!(
                (sol.objective - base.objective).abs() < 1e-9,
                "{racers} racers, run {run}: {} against one racer's {}",
                sol.objective,
                base.objective
            );
            assert_eq!(sol.gap, 0.0);
            assert!((sol.dual_bound - sol.objective).abs() < 1e-9);
            assert_verifies(lp, &sol.x, sol.objective);
            donations += sol.donations;
        }
    }
    donations
}

#[test]
fn every_racer_count_proves_the_single_racer_optimum() {
    // 9 121, 4 233 and 9 268 nodes for one most-fractional racer.
    for (n, seed) in [(30, 1), (30, 2), (40, 1)] {
        let lp = knapsack(n, 2, seed);
        let donated = same_optimum_every_run(&lp, &mip::BranchingRule::most_fractional(), 4);
        assert!(
            donated > 0,
            "n {n}, seed {seed}: the racers never shared a node"
        );
    }
}

#[test]
fn pseudocost_racers_prove_the_same_optimum() {
    let lp = knapsack(40, 2, 2);
    let donated = same_optimum_every_run(
        &lp,
        &mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
        4,
    );
    assert!(donated > 0, "the racers never shared a node");
}

#[test]
fn an_infeasible_model_is_proven_infeasible_by_the_race() {
    // x + y = 1.5 over binaries: fractional root, no integer point anywhere. The proof closes only
    // when every racer is idle and the pool is empty, with no incumbent.
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    let y = b.add_var("y", 1.0, 0.0, 1.0);
    b.add_constraint("half", &[(x, 1.0), (y, 1.0)], 1.5, 1.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    for _ in 0..10 {
        let sol = mip::solve(
            &lp,
            &opts(4).with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Infeasible);
        assert!(sol.x.is_empty());
    }
}

#[test]
fn a_search_that_ends_at_the_root_releases_the_waiting_racers() {
    // No integer columns: the lead solves the LP and returns before any node exists. The helpers
    // must not wait forever.
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let lp = b.build().unwrap();
    let sol = mip::solve(
        &lp,
        &opts(4).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 4.5).abs() < 1e-9);

    // An integral root: the proof closes with the lead's first node.
    let mut int_root = lp.clone();
    int_root.col_type = vec![VarType::Binary; 2];
    int_root.row_upper[0] = 7.0;
    let sol = mip::solve(
        &int_root,
        &opts(4).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 5.0).abs() < 1e-9);
}

#[test]
fn a_node_limit_stops_every_racer_with_a_sound_bound() {
    let lp = knapsack(30, 2, 1);
    let optimum = mip::solve(
        &lp,
        &opts(1).with_brancher(mip::BranchingRule::most_fractional()),
    )
    .objective;
    for racers in [2, 4] {
        for _ in 0..3 {
            let sol = mip::solve(
                &lp,
                &mip::Options {
                    node_limit: Some(60),
                    ..opts(racers)
                }
                .with_brancher(mip::BranchingRule::most_fractional()),
            );
            assert_eq!(sol.status, mip::Status::NodeLimit);
            // Each racer checks the shared count before its next node: at most one node each past
            // the cap.
            assert!(
                sol.nodes >= 60 && sol.nodes < 60 + racers as u64,
                "{}",
                sol.nodes
            );
            // Maximize: the proven bound is at least the optimum, the incumbent at most.
            assert!(
                sol.dual_bound >= optimum - 1e-9,
                "bound {} < optimum {optimum}",
                sol.dual_bound
            );
            if !sol.objective.is_nan() {
                assert!(sol.objective <= optimum + 1e-9);
                assert_verifies(&lp, &sol.x, sol.objective);
            }
        }
    }
}

#[test]
fn a_gap_stop_under_racing_is_within_the_gap() {
    let lp = knapsack(30, 2, 2);
    let optimum = mip::solve(
        &lp,
        &opts(1).with_brancher(mip::BranchingRule::most_fractional()),
    )
    .objective;
    for _ in 0..5 {
        let sol = mip::solve(
            &lp,
            &mip::Options {
                mip_gap: 0.05,
                ..opts(4)
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert!(
            matches!(sol.status, mip::Status::GapLimit | mip::Status::Optimal),
            "{:?}",
            sol.status
        );
        assert!(
            sol.dual_bound >= optimum - 1e-9,
            "bound {} < optimum {optimum}",
            sol.dual_bound
        );
        assert!(sol.gap <= 0.05 + 1e-12);
        assert!((optimum - sol.objective) / optimum.abs().max(1.0) <= 0.05 + 1e-9);
        assert_verifies(&lp, &sol.x, sol.objective);
    }
}

/// The node count when the first incumbent landed, as the search's observer hook reports it.
#[derive(Default)]
struct FirstIncumbent(Mutex<Option<u64>>);

impl Observer for FirstIncumbent {
    fn on_incumbent(&self, e: &SearchEvent) {
        self.0.lock().unwrap().get_or_insert(e.nodes);
    }
}

#[test]
fn a_racing_gap_stop_reads_the_gap_when_the_incumbent_moves() {
    // A gap limit wide enough that the first incumbent closes it, and no heuristic to find one
    // before the tree: the stop must fire at the first loop top after the tree's first incumbent.
    // Reading the gap only every 64 of a racer's own nodes, it waited until one racer had solved
    // 64, however early the incumbent arrived; on a model whose nodes are slow that is never.
    //
    // What is pinned is the nodes the race solves after that incumbent, not its total: how many
    // nodes the two racers solve before a dive reaches the first leaf depends on how the threads
    // are scheduled, and on a slow runner both can dive side by side past 64 together. After the
    // incumbent each racer finishes at most the node in hand before it reads the gap.
    let lp = knapsack(35, 1, 1);
    for run in 0..5 {
        let first = Arc::new(FirstIncumbent::default());
        let mut opts = mip::Options {
            mip_gap: 0.5,
            // No point before the tree: the first incumbent is a leaf the racers reach.
            fix_propagate: false,
            // The pump off too: on by default, it would supply a root point.
            pumps: vec![],
            // And every other root heuristic: without the queue they run before the tree, and
            // the root point they find ends the search before a racer branches. Feasibility
            // jump's point depends on how long it may run, so on a slow runner the tree found the
            // first point instead, and the test read a different search.
            feasibility_jump: false,
            tempering: false,
            dive: false,
            feasible_rounding: false,
            sub_mip: false,
            closed_root: false,
            heuristic_queue: false,
            root_cuts: false,
            ..opts(2)
        };
        opts.callbacks.add_observer(first.clone());
        let sol = mip::solve(
            &lp,
            &opts.with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::GapLimit, "run {run}");
        assert!(sol.gap <= 0.5 + 1e-12);
        assert_verifies(&lp, &sol.x, sol.objective);
        let at = first
            .0
            .lock()
            .unwrap()
            .expect("the tree found an incumbent");
        let after = sol.nodes - at;
        eprintln!(
            "run {run}: first incumbent at node {at}, {} nodes in all",
            sol.nodes
        );
        assert!(
            after <= AFTER_THE_FIRST_INCUMBENT,
            "run {run}: the gap closed with the first incumbent at node {at} but the race solved \
             {after} more"
        );
    }
}

#[test]
fn a_time_limit_under_racing_never_claims_more_than_it_proved() {
    // 77 321 nodes for one racer: a 50 ms budget stops the race mid-search, with nodes in the
    // pool and in flight. The bound must still cover the optimum.
    let lp = knapsack(35, 1, 1);
    let optimum = mip::solve(
        &lp,
        &opts(1).with_brancher(mip::BranchingRule::most_fractional()),
    )
    .objective;
    for racers in [2, 4, 8] {
        let sol = mip::solve(
            &lp,
            &mip::Options {
                time_limit: Some(0.05),
                ..opts(racers)
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        match sol.status {
            mip::Status::TimeLimit => {
                assert!(
                    sol.dual_bound >= optimum - 1e-9,
                    "{racers} racers: bound {} < optimum {optimum}",
                    sol.dual_bound
                );
                if !sol.objective.is_nan() {
                    assert!(sol.objective <= optimum + 1e-9);
                    assert_verifies(&lp, &sol.x, sol.objective);
                }
            }
            mip::Status::Optimal => assert!((sol.objective - optimum).abs() < 1e-9),
            other => panic!("unexpected status {other:?}"),
        }
    }
}
