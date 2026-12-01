//! **The presolved search — correctness gate** (`mip::Options::presolve`). The whole search runs on
//! the model einheit-lp's presolve reduces in its MIP mode, and every incumbent is postsolved and
//! verified on the original model. A presolve changes the tree, never the answer.
//!
//! Arms:
//! * the same optimum with presolve on and off, at one racer and at four, on models the presolve
//!   reduces and on models it cannot, with the reported point feasible on the original model;
//! * the presolve reduced something (non-vacuity), and no candidate was rejected on the way back;
//! * a model the presolve leaves without integer columns, and one it removes entirely, report
//!   the postsolved point;
//! * a model whose integer box holds no integer is proven infeasible by the presolve;
//! * a level-2 point arrives in original space and is verified and imported there.

#![cfg(feature = "mip")]

use std::sync::Arc;

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::incumbent;
use einheit::mip::level2::{Level2, Loopback, SharedIncumbent};
use einheit::model::ModelBuilder;

const INF: f64 = f64::INFINITY;

fn opts(presolve: bool, racers: usize) -> mip::Options {
    mip::Options {
        presolve,
        workers: Some(racers),
        // Fix-and-propagate off: it finds these small models' optima at the root, and the tests
        // count what the search and the level-2 import do.
        fix_propagate: false,
        // The pump off too: on by default, it would supply a root point.
        pumps: vec![],
        // The closed-root phase off, for the same reason: with no root point it finds them.
        closed_root: false,
        ..mip::Options::default()
    }
}

/// min −3a − 2b − 4c + s + f  s.t.  a ≤ 4.5,  a + b + c + s = 12,  2a + 3b + 4c + f ≤ 20.5, with a, b, c
/// integer in [0, 10], f integer fixed at 3 and s free. The presolve fixes f, turns the singleton
/// row into a ≤ 4 and substitutes the free s out of the equation.
fn reducible() -> Model {
    let mut bld = ModelBuilder::new();
    let a = bld.add_var("a", -3.0, 0.0, 10.0);
    let b = bld.add_var("b", -2.0, 0.0, 10.0);
    let c = bld.add_var("c", -4.0, 0.0, 10.0);
    let s = bld.add_var("s", 1.0, -INF, INF);
    let f = bld.add_var("f", 1.0, 3.0, 3.0);
    bld.add_constraint("single", &[(a, 1.0)], -INF, 4.5);
    bld.add_constraint(
        "balance",
        &[(a, 1.0), (b, 1.0), (c, 1.0), (s, 1.0)],
        12.0,
        12.0,
    );
    bld.add_constraint("cap", &[(a, 2.0), (b, 3.0), (c, 4.0), (f, 1.0)], -INF, 20.5);
    let mut lp = bld.build().unwrap();
    lp.col_type = vec![
        VarType::Integer,
        VarType::Integer,
        VarType::Integer,
        VarType::Continuous,
        VarType::Integer,
    ];
    lp
}

/// A 30-item, 3-row 0/1 multi-knapsack with pseudo-random weights: a real tree, which the
/// presolve cannot reduce.
fn multi_knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let mut seed: u64 = 0x2674;
    let mut next = |lo: u64, span: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (lo + (seed >> 33) % span) as f64
    };
    let n = 30;
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), next(10, 90), 0.0, 1.0))
        .collect();
    for i in 0..3 {
        let row: Vec<_> = vars.iter().map(|&v| (v, next(5, 60))).collect();
        let cap = 0.4 * row.iter().map(|&(_, w)| w).sum::<f64>();
        b.add_constraint(format!("c{i}"), &row, -INF, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

#[test]
fn the_same_optimum_with_presolve_on_and_off() {
    for lp in [reducible(), multi_knapsack()] {
        let off = mip::solve(
            &lp,
            &opts(false, 1).with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(off.status, mip::Status::Optimal);
        assert!(off.presolved.is_none());
        for racers in [1, 4] {
            let on = mip::solve(
                &lp,
                &opts(true, racers).with_brancher(mip::BranchingRule::most_fractional()),
            );
            assert_eq!(
                on.status,
                mip::Status::Optimal,
                "{}, {racers} racers",
                lp.name
            );
            assert!(
                (on.objective - off.objective).abs() <= 1e-9 * off.objective.abs().max(1.0),
                "presolve on {} against off {} at {racers} racers",
                on.objective,
                off.objective
            );
            assert_eq!(on.x.len(), lp.num_cols(), "x is reported in original space");
            let check = incumbent::verify(&lp, &on.x, 1e-6, 1e-6).expect("x is feasible");
            assert!((check.objective - on.objective).abs() <= 1e-9);
            assert_eq!(on.postsolve_rejects, 0);
        }
    }
}

#[test]
fn the_presolve_reduces_what_it_can_and_nothing_is_rejected() {
    let on = mip::solve(
        &reducible(),
        &opts(true, 1).with_brancher(mip::BranchingRule::most_fractional()),
    );
    let ((r0, c0), (r1, c1)) = on.presolved.expect("the presolve ran");
    assert_eq!((r0, c0), (3, 5));
    assert!(r1 < r0 && c1 < c0, "rows {r0}>{r1}, columns {c0}>{c1}");
    assert_eq!(on.postsolve_rejects, 0);
}

#[test]
fn a_model_the_presolve_leaves_without_integers_reports_the_postsolved_point() {
    // min x + z1 + 2·z2  s.t.  x + z1 + z2 ≥ 2.5,  z1 − z2 ≤ 1, x integer fixed at 1, z1, z2 ≥ 0.
    // The presolve fixes x, and the continuous rest is an LP with optimum z1 = 1.25, z2 = 0.25.
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 1.0, 1.0);
    let z1 = b.add_var("z1", 1.0, 0.0, INF);
    let z2 = b.add_var("z2", 2.0, 0.0, INF);
    b.add_constraint("need", &[(x, 1.0), (z1, 1.0), (z2, 1.0)], 2.5, INF);
    b.add_constraint("spread", &[(z1, 1.0), (z2, -1.0)], -INF, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer, VarType::Continuous, VarType::Continuous];
    let on = mip::solve(
        &lp,
        &opts(true, 1).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(on.status, mip::Status::Optimal);
    assert!((on.objective - 2.75).abs() < 1e-9, "{}", on.objective);
    let want = [1.0, 1.25, 0.25];
    assert!(
        on.x.iter().zip(want).all(|(v, w)| (v - w).abs() < 1e-9),
        "{:?}",
        on.x
    );
}

#[test]
fn a_model_the_presolve_removes_entirely_reports_the_postsolved_point() {
    // min x + y  s.t.  x + y ≤ 4, x integer fixed at 2, y integer fixed at 1: both columns are
    // fixed, the row is then empty, and nothing is left to search.
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 2.0, 2.0);
    let y = b.add_var("y", 1.0, 1.0, 1.0);
    b.add_constraint("cap", &[(x, 1.0), (y, 1.0)], -INF, 4.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    let on = mip::solve(
        &lp,
        &opts(true, 1).with_brancher(mip::BranchingRule::most_fractional()),
    );
    let ((_, _), (r1, c1)) = on.presolved.expect("the presolve ran");
    assert_eq!((r1, c1), (0, 0), "the presolve removed the whole model");
    assert_eq!(on.status, mip::Status::Optimal);
    assert_eq!(on.x, vec![2.0, 1.0]);
    assert!((on.objective - 3.0).abs() < 1e-9);
}

#[test]
fn a_model_whose_integer_box_holds_no_integer_is_infeasible() {
    // x integer in [0.2, 0.8]: no integer point, which the presolve's rounding proves.
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.2, 0.8);
    let y = b.add_var("y", 1.0, 0.0, 1.0);
    b.add_constraint("row", &[(x, 1.0), (y, 1.0)], 0.5, INF);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer, VarType::Continuous];
    let on = mip::solve(
        &lp,
        &opts(true, 1).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(on.status, mip::Status::Infeasible);
    assert!(on.presolved.is_some());
    assert_eq!(
        mip::solve(
            &lp,
            &opts(false, 1).with_brancher(mip::BranchingRule::most_fractional())
        )
        .status,
        mip::Status::Infeasible
    );
}

#[test]
fn a_level2_point_in_original_space_is_imported_on_a_presolved_search() {
    // The presolved model has fewer columns than the original; the hub's point is the
    // original's, so it is verified and installed on the original, not the searched model.
    let lp = reducible();
    let plain = mip::solve(
        &lp,
        &opts(false, 1).with_brancher(mip::BranchingRule::most_fractional()),
    );
    let hub = Loopback::new(false);
    hub.publish(&SharedIncumbent {
        objective: plain.objective,
        x: plain.x.clone(),
    });
    // Root cuts off: the loop closes this model's root before the search reads the hub.
    let on = mip::solve(
        &lp,
        &mip::Options {
            level2: Some(Arc::new(hub.endpoint())),
            root_cuts: false,
            ..opts(true, 1)
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(on.status, mip::Status::Optimal);
    assert_eq!(on.level2_imports, 1);
    assert_eq!(on.level2_rejects, 0);
    assert!((on.objective - plain.objective).abs() < 1e-9);
}
