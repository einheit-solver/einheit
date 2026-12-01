//! The closed-root phase (`closed_root`): when the root heuristics leave no incumbent, the lead
//! cuts on from the root's relaxation and solves RENS around that loop's point.
//!
//! Arms:
//! * with the root heuristics and the shipped cut loop off, the phase runs, its RENS finds a
//!   point, and the search proves the same optimum as without it;
//! * with an incumbent from the root heuristics, the phase does not run;
//! * with the ladder, the phase still finds a point and keeps the optimum.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max Σ v_i x_i over a knapsack row and a cover row: the root LP is fractional and its
/// integral columns sit at 0 or 1, so RENS around it has room for an integer point.
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w = [3.0, 4.0, 5.0, 6.0, 7.0, 3.0, 2.0, 5.0];
    let v = [4.0, 5.0, 7.0, 8.0, 9.0, 3.0, 2.0, 6.0];
    let x: Vec<_> = (0..w.len())
        .map(|i| b.add_var(format!("x{i}"), v[i], 0.0, 1.0))
        .collect();
    let row: Vec<_> = x.iter().zip(&w).map(|(&c, &a)| (c, a)).collect();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, 17.0);
    b.add_constraint(
        "pick",
        &[(x[0], 1.0), (x[2], 1.0), (x[4], 1.0)],
        f64::NEG_INFINITY,
        2.0,
    );
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; w.len()];
    lp
}

fn opts(closed_root: bool, heuristics: bool) -> mip::Options {
    mip::Options {
        // One racer and no presolve: the root is the model as given, the same way every run.
        workers: Some(1),
        presolve: false,
        // The phase runs only without an incumbent: these arms decide whether the root
        // heuristics leave one.
        fix_propagate: heuristics,
        // The pump is a root heuristic too, and on by default.
        pumps: if heuristics {
            vec![mip::fp::PumpConfig::default()]
        } else {
            vec![]
        },
        heuristic_queue: false,
        // The phase runs where the shipped loop left the root bound unmoved; without that loop
        // the bound is the root LP's.
        root_cuts: false,
        closed_root,
        ..mip::Options::default()
    }
}

#[test]
fn the_phase_finds_a_point_and_keeps_the_optimum() {
    let lp = knapsack();
    let off = mip::solve(&lp, &opts(false, false));
    let on = mip::solve(&lp, &opts(true, false));
    assert_eq!(off.status, mip::Status::Optimal);
    assert_eq!(on.status, mip::Status::Optimal);
    assert!(
        (off.objective - on.objective).abs() <= 1e-9,
        "off {} vs on {}",
        off.objective,
        on.objective
    );
    assert!(
        on.root_lp_bound > on.objective + 1e-6,
        "the root LP must be fractional here: bound {} objective {}",
        on.root_lp_bound,
        on.objective
    );
    assert!(on.closed_root_found, "the phase's RENS found a point");
    assert!(
        !off.closed_root_found,
        "without the option the phase does not run"
    );
}

#[test]
fn the_phase_stays_out_when_the_root_has_a_point() {
    let lp = knapsack();
    let on = mip::solve(&lp, &opts(true, true));
    assert_eq!(on.status, mip::Status::Optimal);
    assert!(
        on.fixprop_found >= 1,
        "fix-and-propagate finds a point at the root here"
    );
    assert_eq!((on.closed_root_rounds, on.closed_root_found), (0, false));
}

#[test]
fn the_ladder_finds_a_point_and_keeps_the_optimum() {
    // The ladder (`closed_root_ladder`) runs the phase's loop in stretches of 1, 2, 4, ... rounds
    // with RENS after each; it must still find a point and prove the same optimum.
    let lp = knapsack();
    let off = mip::solve(&lp, &opts(true, false));
    let ladder = mip::solve(
        &lp,
        &mip::Options {
            closed_root_ladder: true,
            ..opts(true, false)
        },
    );
    assert_eq!(ladder.status, mip::Status::Optimal);
    assert!(
        (off.objective - ladder.objective).abs() <= 1e-9,
        "off {} vs ladder {}",
        off.objective,
        ladder.objective
    );
    assert!(ladder.closed_root_found, "the ladder's RENS found a point");
    assert!(ladder.closed_root_rounds >= 1, "the ladder ran a stretch");
}
