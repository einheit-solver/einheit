//! The root LP solved by the interior-point method crossed over to a basis (`root_lp: Ipm`).
//!
//! Arms:
//! * the interior-point root reaches the dual simplex root's optimum, on a model that branches;
//! * non-vacuity: the interior-point route reports its iterations, and the dual route none;
//! * the raced root (`root_lp: Race`) reaches the same optimum and root bound, whichever wins.
//! * an infinite head start for the dual simplex keeps the interior-point method from starting.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max 5a + 4b + 3c + 7d + 6e  s.t. two knapsack rows and one cover row over binaries, with a
/// continuous slack column: the root LP is fractional, so the cut loop and the tree both run
/// from the root's basis.
fn two_knapsacks() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let a = b.add_var("a", 5.0, 0.0, 1.0);
    let bb = b.add_var("b", 4.0, 0.0, 1.0);
    let c = b.add_var("c", 3.0, 0.0, 1.0);
    let d = b.add_var("d", 7.0, 0.0, 1.0);
    let e = b.add_var("e", 6.0, 0.0, 1.0);
    let s = b.add_var("s", -0.5, 0.0, 4.0);
    b.add_constraint(
        "w1",
        &[(a, 3.0), (bb, 2.0), (c, 2.0), (d, 4.0), (e, 3.0), (s, -1.0)],
        f64::NEG_INFINITY,
        7.0,
    );
    b.add_constraint(
        "w2",
        &[(a, 2.0), (bb, 3.0), (c, 1.0), (d, 3.0), (e, 4.0)],
        f64::NEG_INFINITY,
        8.0,
    );
    b.add_constraint(
        "pick",
        &[(a, 1.0), (d, 1.0), (e, 1.0)],
        f64::NEG_INFINITY,
        2.0,
    );
    let mut lp = b.build().unwrap();
    lp.col_type = vec![
        VarType::Binary,
        VarType::Binary,
        VarType::Binary,
        VarType::Binary,
        VarType::Binary,
        VarType::Continuous,
    ];
    lp
}

fn opts(root_lp: mip::RootLp) -> mip::Options {
    mip::Options {
        // One racer and no presolve: the root LP solves this model as given, the same way every
        // run.
        workers: Some(1),
        presolve: false,
        root_lp,
        ..mip::Options::default()
    }
}

#[test]
fn the_interior_point_root_reaches_the_dual_roots_optimum() {
    let lp = two_knapsacks();
    let dual = mip::solve(&lp, &opts(mip::RootLp::Dual));
    let ipm = mip::solve(&lp, &opts(mip::RootLp::Ipm));
    assert_eq!(dual.status, mip::Status::Optimal);
    assert_eq!(ipm.status, mip::Status::Optimal);
    assert!(
        (dual.objective - ipm.objective).abs() <= 1e-9,
        "dual {} vs ipm {}",
        dual.objective,
        ipm.objective
    );
    assert!(
        (dual.root_lp_bound - ipm.root_lp_bound).abs() <= 1e-6,
        "the two roots solve the same LP: {} vs {}",
        dual.root_lp_bound,
        ipm.root_lp_bound
    );
    // Non-vacuity: the root is fractional, so the search had to work from the root's basis.
    assert!(
        dual.root_lp_bound > dual.objective + 1e-6,
        "the root LP must be fractional here: bound {} objective {}",
        dual.root_lp_bound,
        dual.objective
    );
    assert_eq!(
        dual.root_ipm.iters, 0,
        "the dual route runs no interior point"
    );
    assert!(ipm.root_ipm.iters > 0, "the interior-point route ran");
}

/// The raced root (`root_lp: Race`) takes whichever method reaches the optimum first, so its
/// answer and root bound are the dual simplex root's whichever wins, at one racer and at four.
#[test]
fn the_raced_root_reaches_the_dual_roots_optimum() {
    let lp = two_knapsacks();
    let dual = mip::solve(&lp, &opts(mip::RootLp::Dual));
    for racers in [1, 4] {
        let race = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(racers),
                // No head start: the interior-point method races from the start and can win.
                root_ipm_head_start_secs: 0.0,
                ..opts(mip::RootLp::Race)
            },
        );
        assert_eq!(race.status, mip::Status::Optimal, "{racers} racers");
        assert!(
            (dual.objective - race.objective).abs() <= 1e-9,
            "{racers} racers: dual {} vs race {}",
            dual.objective,
            race.objective
        );
        assert!(
            (dual.root_lp_bound - race.root_lp_bound).abs() <= 1e-6,
            "{racers} racers: the race solves the same LP: {} vs {}",
            dual.root_lp_bound,
            race.root_lp_bound
        );
    }
}

/// An infinite head start (`root_ipm_head_start_secs`) never starts the interior-point method: the
/// dual simplex finishes first every time, its thread wakes the waiting one, and the root is the
/// dual simplex's.
#[test]
fn an_infinite_head_start_keeps_the_dual_roots_basis() {
    let lp = two_knapsacks();
    let dual = mip::solve(&lp, &opts(mip::RootLp::Dual));
    for _ in 0..20 {
        let race = mip::solve(
            &lp,
            &mip::Options {
                root_ipm_head_start_secs: f64::INFINITY,
                ..opts(mip::RootLp::Race)
            },
        );
        assert_eq!(race.status, mip::Status::Optimal);
        assert!((dual.objective - race.objective).abs() <= 1e-9);
        assert_eq!(
            race.root_ipm.iters, 0,
            "the interior-point method never ran"
        );
        assert!(!race.root_ipm.converged);
    }
}
