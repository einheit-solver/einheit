//! A time limit outside (0, ∞) never panics the MIP solve, at one racer or several and by every
//! root LP method (the dual simplex, the interior-point method, the two raced). NaN, `+∞`
//! and a limit too far ahead for the clock are no limit, so the search proves its optimum; a
//! negative limit is zero seconds, so the search stops or answers correctly. Every budget the
//! search derives from the limit, and the LP solves it hands one to, must take it.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip::{Options, RootLp, Status, solve};
use einheit::model::ModelBuilder;

/// A two-item knapsack: max `5x + 4y` with `6x + 4y ≤ 9` over binaries. Both items do not fit,
/// so the optimum takes `x` alone, objective 5; the relaxation's is 8.
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 5.0, 0.0, 1.0);
    let y = b.add_var("y", 4.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 9.0);
    let mut lp = b.build().unwrap();
    lp.sense = Sense::Maximize;
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// The limits the library API once panicked on, then the extremes beside them.
const LIMITS: [f64; 6] = [
    -1.0,
    f64::NAN,
    f64::INFINITY,
    1e18,
    f64::NEG_INFINITY,
    f64::MAX,
];

#[test]
fn the_search_takes_any_time_limit() {
    let lp = knapsack();
    for (racers, root_lp) in [1, 2]
        .into_iter()
        .flat_map(|r| [RootLp::Dual, RootLp::Ipm, RootLp::Race].map(|m| (r, m)))
    {
        for limit in LIMITS {
            let sol = solve(
                &lp,
                &Options {
                    time_limit: Some(limit),
                    workers: Some(racers),
                    root_lp,
                    ..Options::default()
                },
            );
            let at = format!("racers {racers}, root LP {root_lp:?}, limit {limit}");
            if limit.is_nan() || limit > 0.0 {
                assert_eq!(sol.status, Status::Optimal, "{at}");
            }
            if sol.status == Status::Optimal {
                assert!(
                    (sol.objective - 5.0).abs() < 1e-9,
                    "{at}: {}",
                    sol.objective
                );
            }
        }
    }
}
