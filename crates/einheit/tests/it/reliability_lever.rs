//! Lever gate for reliability branching (Achterberg, Koch & Martin 2005): a branching rule
//! reshapes the tree, never the answer. Arm 1 is the same-optimum oracle against the pseudocost
//! carry, at one racer and at four; arm 2 proves the lever fired — child LPs were solved, and
//! their gains reached the pseudocosts through the rule, not the driver's observe hook alone.
//! Determinism at one racer rides along.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

use crate::common::decimal::{Lcg, decimal_model};

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — optimum 3 at (1, 0).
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
        &[
            ("table", "racer"),
            ("sb_budget", quotient.as_str()),
            // The budget alone: the allowance is the rule's default and is its own tests'.
            ("sb_allowance", "off"),
        ],
    )
    .unwrap()
}

/// Reliability branching on per-racer tables with no strong-branching allowance: the rule these
/// tests compare a budget or an allowance with. The allowance is the rule's default, so the arm
/// without one says so.
fn unbounded() -> mip::BranchingRule {
    mip::BranchingRule::builtin(
        "reliability",
        &[("table", "racer"), ("sb_allowance", "off")],
    )
    .unwrap()
}

/// Reliability branching on per-racer tables, with a strong-branching allowance of `share`
/// iterations per iteration of the search's other LPs and `free` more.
fn allowed(share: f64, free: u64) -> mip::BranchingRule {
    let (share, free) = (share.to_string(), free.to_string());
    mip::BranchingRule::builtin(
        "reliability",
        &[
            ("table", "racer"),
            ("sb_allowance", share.as_str()),
            ("sb_allowance_free", free.as_str()),
        ],
    )
    .unwrap()
}

fn opts(racers: usize) -> mip::Options {
    mip::Options {
        workers: Some(racers),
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
        heuristic_queue_one_racer: false,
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
            let rel = mip::solve(&lp, &opts(racers).with_brancher(unbounded()));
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
    let a = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
    let b = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
    assert_eq!(a.objective.to_bits(), b.objective.to_bits());
    assert_eq!(
        (a.nodes, a.lp_iters, a.sb_probes),
        (b.nodes, b.lp_iters, b.sb_probes)
    );
}

/// min −x s.t. 2x ≤ 1.2, x ∈ {0, 1}: the root sits at x = 0.6, and its up child is infeasible.
fn up_child_infeasible() -> Model {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", -1.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 2.0)], f64::NEG_INFINITY, 1.2);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer];
    lp
}

/// 2x = 1, x ∈ {0, 1}: the root sits at x = ½, and both children are infeasible.
fn both_children_infeasible() -> Model {
    let mut b = ModelBuilder::new();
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
    let rel = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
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
    let rel = mip::solve(&lp, &search.clone().with_brancher(unbounded()));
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
    let free = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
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
    let free = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
    let loose = mip::solve(&lp, &opts(1).with_brancher(budgeted(1e12)));
    assert_eq!(loose.sb_budget_skips, 0);
    assert_eq!(free.objective.to_bits(), loose.objective.to_bits());
    assert_eq!(
        (free.nodes, free.lp_iters, free.sb_probes),
        (loose.nodes, loose.lp_iters, loose.sb_probes)
    );
}

#[test]
fn a_binding_allowance_keeps_the_optimum_and_skips_candidates() {
    // A share small enough to bind on the multi-knapsack's tree, with nothing free: strong
    // branching below the root runs out, and the candidates it skips keep their pseudocost
    // scores.
    const TIGHT: f64 = 0.05;
    for lp in [knapsack(), deeper(), multi_knapsack()] {
        let carry = mip::solve(
            &lp,
            &opts(1).with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        );
        for racers in [1, 4] {
            let rel = mip::solve(&lp, &opts(racers).with_brancher(allowed(TIGHT, 0)));
            assert_eq!(rel.status, mip::Status::Optimal, "{racers} racers");
            assert!(
                (rel.objective - carry.objective).abs() < 1e-9,
                "{racers} racers: the allowance changed the answer: {} vs {}",
                rel.objective,
                carry.objective
            );
        }
    }
    let lp = multi_knapsack();
    let free = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
    let tight = mip::solve(&lp, &opts(1).with_brancher(allowed(TIGHT, 0)));
    assert_eq!(free.sb_budget_skips, 0, "no allowance, nothing skipped");
    assert!(tight.sb_budget_skips > 0, "the allowance never bound");
    assert!(
        tight.sb_iters < free.sb_iters,
        "a binding allowance spent no less on strong branching: {} vs {}",
        tight.sb_iters,
        free.sb_iters
    );
    // Four racers spend from one allowance: together they take no more than a share of the
    // search's other LP iterations beyond the root's own probes, which one racer's first node
    // below the root can overshoot by the probes it had started.
    let four = mip::solve(&lp, &opts(4).with_brancher(allowed(TIGHT, 0)));
    assert!(
        four.sb_budget_skips > 0,
        "the allowance never bound at four racers"
    );
}

#[test]
fn an_allowance_that_never_binds_walks_the_unbounded_tree() {
    // One racer: free iterations no search can spend decide every node as no allowance does,
    // and so does the default allowance on a tree this small.
    let lp = multi_knapsack();
    let free = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
    for rule in [allowed(0.0, 1_000_000_000_000), allowed(0.5, 100_000)] {
        let loose = mip::solve(&lp, &opts(1).with_brancher(rule));
        assert_eq!(loose.sb_budget_skips, 0);
        assert_eq!(free.objective.to_bits(), loose.objective.to_bits());
        assert_eq!(
            (free.nodes, free.lp_iters, free.sb_probes),
            (loose.nodes, loose.lp_iters, loose.sb_probes)
        );
    }
    assert!(
        free.sb_iters < 100_000,
        "the model outgrew the default's free iterations: {}",
        free.sb_iters
    );
}

#[test]
fn the_allowance_settings_refuse_what_they_cannot_read() {
    let rule = |settings: &[(&str, &str)]| mip::BranchingRule::builtin("reliability", settings);
    assert!(rule(&[("sb_allowance", "0.5")]).is_ok());
    assert!(rule(&[("sb_allowance", "off")]).is_ok());
    assert!(rule(&[("sb_allowance", "-1")]).is_err());
    assert!(rule(&[("sb_allowance", "half")]).is_err());
    assert!(rule(&[("sb_allowance", "0.5"), ("sb_allowance_free", "0")]).is_ok());
    assert!(rule(&[("sb_allowance", "0.5"), ("sb_allowance_free", "-5")]).is_err());
}

/// The allowance on random models with decimal data: a share small enough to bind with nothing
/// free, and the rule's default, against the rule without one. A branching rule decides the path
/// and never the answer, so every search ends optimal at one objective, which is the enumerated
/// optimum where the model has no continuous column.
#[test]
fn an_allowance_reports_what_the_unbounded_rule_reports() {
    let mut rng = Lcg(0x0a11_03a5);
    let (mut bound, mut enumerated) = (0usize, 0usize);
    let mut wrong: Vec<String> = Vec::new();
    for index in 0..1_500 {
        let (lp, _, truth) = decimal_model(&mut rng);
        let free = mip::solve(&lp, &opts(1).with_brancher(unbounded()));
        if free.status != mip::Status::Optimal {
            wrong.push(format!(
                "model {index}: the rule without an allowance ends {:?}",
                free.status
            ));
            continue;
        }
        let scale = free.objective.abs().max(1.0);
        if let Some(want) = truth {
            enumerated += 1;
            if (free.objective - want).abs() > 1e-6 * want.abs().max(1.0) {
                wrong.push(format!(
                    "model {index}: the rule without an allowance reports {} against the \
                     enumerated {want}",
                    free.objective
                ));
            }
        }
        for (name, rule) in [
            ("a binding allowance", allowed(0.05, 0)),
            ("the default allowance", allowed(0.5, 100_000)),
        ] {
            let got = mip::solve(&lp, &opts(1).with_brancher(rule));
            if got.status != mip::Status::Optimal {
                wrong.push(format!("model {index}, {name}: ends {:?}", got.status));
            } else if (got.objective - free.objective).abs() > 1e-6 * scale {
                wrong.push(format!(
                    "model {index}, {name}: {} against {}",
                    got.objective, free.objective
                ));
            }
            if name == "a binding allowance" {
                bound += usize::from(got.sb_budget_skips > 0);
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} findings:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(20)].join("\n")
    );
    eprintln!("1500 models: the tight allowance bound on {bound}, {enumerated} enumerated");
    // Non-vacuity: the tight allowance leaves candidates unevaluated on models of the battery.
    assert!(bound >= 50, "the allowance bound on {bound} models");
    assert!(
        enumerated >= 200,
        "{enumerated} models are held to an enumerated optimum"
    );
}
