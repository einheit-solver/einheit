//! The node handle's correctness gate ([`mip::Options::node_handle`], the persistent warm-start
//! handle of ADR 0079 (the persistent warm-start handle moves its parts through the solver, and
//! keys the fast path on the basis statement)):
//!
//! 1. **Same optimum.** With the handle on, every model proves the optimum it proves with the
//!    handle off — at one racer, and repeatedly at four (a race is only as correct as its worst
//!    run) — and the reported point verifies on the model; with `root_cuts` on too.
//! 2. **The handle is used.** A plunged child re-solves on its parent's factorization, so with
//!    the handle on a search factorizes far fewer times than with it off, where every node
//!    factorizes at least once.
//! 3. **Reproducible.** At one racer the handle's search is the same run after run.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// Tiny deterministic LCG — the models are reproducible bit for bit.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

/// A correlated 0-1 knapsack with `m` rows at half the row weight: a weak LP bound and a tree of
/// thousands of nodes.
fn knapsack(n: usize, m: usize, seed: u64) -> Model {
    let mut rng = Lcg(seed);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w: Vec<Vec<f64>> = (0..m)
        .map(|_| (0..n).map(|_| rng.int(3, 99) as f64).collect())
        .collect();
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), w[0][j] + 10.0, 0.0, 1.0))
        .collect();
    for (i, wi) in w.iter().enumerate() {
        let row: Vec<_> = vars.iter().zip(wi).map(|(&v, &c)| (v, c)).collect();
        let cap = (row.iter().map(|(_, w)| w).sum::<f64>() / 2.0).floor();
        b.add_constraint(format!("cap{i}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// A general-integer model with equality rows and continuous columns — branching that is not a
/// fixing, and rows the warm starts must keep tight.
fn general_integer(seed: u64) -> Model {
    let mut rng = Lcg(seed);
    let (n_int, n_cont, m) = (12, 4, 6);
    let mut b = ModelBuilder::new();
    let vars: Vec<_> = (0..n_int + n_cont)
        .map(|j| {
            let hi = if j < n_int { 6.0 } else { 20.0 };
            b.add_var(format!("x{j}"), rng.int(-9, 4) as f64, 0.0, hi)
        })
        .collect();
    let anchor: Vec<f64> = (0..n_int + n_cont)
        .map(|j| {
            if j < n_int {
                rng.int(0, 6) as f64
            } else {
                10.0
            }
        })
        .collect();
    for i in 0..m {
        let mut row = Vec::new();
        for (j, &v) in vars.iter().enumerate() {
            if rng.int(0, 2) == 0 {
                continue;
            }
            let a = rng.int(-4, 7) as f64;
            if a != 0.0 {
                row.push((j, v, a));
            }
        }
        if row.is_empty() {
            continue;
        }
        let at: f64 = row.iter().map(|&(j, _, a)| a * anchor[j]).sum();
        let row: Vec<_> = row.into_iter().map(|(_, v, a)| (v, a)).collect();
        if i % 3 == 0 {
            b.add_constraint(format!("e{i}"), &row, at, at);
        } else {
            b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, at + 3.5);
        }
    }
    let mut lp = b.build().unwrap();
    for j in 0..n_int {
        lp.col_type[j] = VarType::Integer;
    }
    lp
}

fn models() -> Vec<Model> {
    let mut v: Vec<Model> = (1..=3).map(|s| knapsack(22, 2, s)).collect();
    v.extend((1..=4).map(general_integer));
    v
}

fn run(lp: &Model, racers: usize, node_handle: bool, root_cuts: bool) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(racers),
            node_handle,
            root_cuts,
            // Far above any model here (the largest proves in under 1,000 nodes): a handle that
            // loses a node's bounds makes the search run away, and this turns that into a failed
            // status instead of a hung test.
            node_limit: Some(50_000),
            // The dual-simplex root: runs are compared tree for tree, and a raced root can take
            // either method's basis.
            root_lp: mip::RootLp::Dual,
            // Runs are compared tree for tree: a lone racer's heuristics budget admits node jobs
            // by wall time, which can differ run to run.
            heuristic_budget_share_one_racer: 0.0,
            // No conflict analysis: its learned rows shrink these trees below the node counts
            // the reads need.
            conflict_analysis: false,
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap()),
    )
}

/// `x` is integral where it must be, inside every bound and row of the model, and scores
/// `objective`.
fn assert_verifies(lp: &Model, x: &[f64], objective: f64) {
    assert_eq!(x.len(), lp.num_cols());
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        if lp.is_integer(j) {
            assert_eq!(v, v.round(), "x[{j}] = {v} not integral");
        }
        assert!(v >= lp.col_lower[j] - 1e-9 && v <= lp.col_upper[j] + 1e-9);
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    for (i, &a) in act.iter().enumerate() {
        assert!(a <= lp.row_upper[i] + 1e-6 && a >= lp.row_lower[i] - 1e-6);
    }
    let obj: f64 = lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset;
    assert!(
        (obj - objective).abs() < 1e-6,
        "scores {obj}, reported {objective}"
    );
}

fn same_answer(base: &mip::Solution, got: &mip::Solution, what: &str) {
    assert_eq!(got.status, base.status, "{what}");
    if base.status == mip::Status::Optimal {
        assert!(
            (got.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
            "{what}: {} against {}",
            got.objective,
            base.objective
        );
    }
}

/// Arm 1: the handle proves the handle-off optimum at one racer and at four, with and without
/// root cuts.
#[test]
fn the_handle_proves_the_same_optimum() {
    for (k, lp) in models().iter().enumerate() {
        for root_cuts in [false, true] {
            let base = run(lp, 1, false, root_cuts);
            assert!(
                matches!(base.status, mip::Status::Optimal | mip::Status::Infeasible),
                "model {k}: {:?}",
                base.status
            );
            let one = run(lp, 1, true, root_cuts);
            same_answer(
                &base,
                &one,
                &format!("model {k}, cuts {root_cuts}, 1 racer"),
            );
            assert!(one.node_handle && !base.node_handle);
            if one.status == mip::Status::Optimal {
                assert_verifies(lp, &one.x, one.objective);
            }
            for rep in 0..3 {
                let four = run(lp, 4, true, root_cuts);
                same_answer(
                    &base,
                    &four,
                    &format!("model {k}, cuts {root_cuts}, 4 racers, run {rep}"),
                );
                if four.status == mip::Status::Optimal {
                    assert_verifies(lp, &four.x, four.objective);
                }
            }
        }
    }
}

/// Arm 2: the handle is used. Off, every node factorizes at least once; on, a plunged child
/// re-solves on its parent's factorization, so a search of hundreds of nodes factorizes far
/// fewer times.
#[test]
fn plunged_children_skip_the_factorization() {
    let lp = knapsack(22, 2, 2);
    let off = run(&lp, 1, false, false);
    let on = run(&lp, 1, true, false);
    assert!(
        off.nodes > 200,
        "a search of {} nodes is too small to read",
        off.nodes
    );
    assert!(
        off.lp_refactorizes >= off.nodes,
        "off: {} factorizations for {} nodes",
        off.lp_refactorizes,
        off.nodes
    );
    // A plunge takes one child of every node it solves on the handle's own factorization; the
    // sibling and every heap pick restore theirs. Measured at about half the handle-off count.
    assert!(
        4 * on.lp_refactorizes < 3 * off.lp_refactorizes,
        "on: {} factorizations against {} off — the plunge does not reuse the handle",
        on.lp_refactorizes,
        off.lp_refactorizes
    );
}

/// Arm 3: the handle's search is reproducible — at one racer, the same model gives the same
/// tree run after run.
///
/// It is not the handle-off tree. A child re-solved on its parent's updated factorization gets
/// the point the stateless entry's fresh factorization gets to within rounding, and a primal
/// degenerate tie can then leave a different basic variable at the same point (on the knapsack
/// below with cuts, one node in 782: a column at 1 stays basic off, a column at 5e-17 stays basic
/// on). The children inherit that basis, so the trees can part while every node LP agrees.
#[test]
fn one_racer_repeats_its_tree() {
    for (k, lp) in models().iter().enumerate() {
        for root_cuts in [false, true] {
            let first = run(lp, 1, true, root_cuts);
            let again = run(lp, 1, true, root_cuts);
            let what = format!("model {k}, cuts {root_cuts}");
            assert_eq!(again.nodes, first.nodes, "{what}: nodes");
            assert_eq!(again.lp_iters, first.lp_iters, "{what}: pivots");
            assert_eq!(
                again.lp_refactorizes, first.lp_refactorizes,
                "{what}: factorizations"
            );
        }
    }
}

/// With Local-MIP on, a point it hands over after the search halted was installed unpolished: its
/// continuous columns sat inside the feasibility tolerance, so it read better than the optimum the
/// search had just proved (model 3: -313.79181 against -313.79167, in up to half of the runs).
/// Every run at four racers proves the one-racer optimum.
#[test]
fn local_mips_points_after_the_halt_never_beat_the_proven_optimum() {
    let lp = &models()[3];
    let opts = |racers| {
        mip::Options {
            workers: Some(racers),
            node_handle: true,
            root_cuts: true,
            local_mip: true,
            node_limit: Some(50_000),
            root_lp: mip::RootLp::Dual,
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap())
    };
    let base = mip::solve(lp, &opts(1));
    assert_eq!(base.status, mip::Status::Optimal);
    for run in 0..40 {
        let four = mip::solve(lp, &opts(4));
        same_answer(&base, &four, &format!("run {run}"));
        assert_verifies(lp, &four.x, four.objective);
    }
}
