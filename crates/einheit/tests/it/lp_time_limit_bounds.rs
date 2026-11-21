//! A time limit outside (0, ∞) never panics the solve. NaN, `+∞` and a limit too far ahead for
//! the clock are no limit, so the solve proves its optimum; a negative limit is zero seconds, so
//! the solve stops or answers correctly. Both the simplex and the interior-point method build a
//! deadline from the limit, and both are driven here.

use einheit::lp::ipm::{self, IpmOptions};
use einheit::lp::{Model, Options, PresolveMode, Sense, Status, simplex};
use einheit::model::ModelBuilder;

/// The relaxation of a two-item knapsack: max `5x + 4y` with `6x + 4y ≤ 9`, `x, y ∈ [0, 1]`.
/// `y` is worth more per unit of capacity, so its optimum is `y = 1, x = 5/6`, objective 49/6.
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 5.0, 0.0, 1.0);
    let y = b.add_var("y", 4.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 9.0);
    let mut lp = b.build().unwrap();
    lp.sense = Sense::Maximize;
    lp
}

fn opts(time_limit: f64) -> Options {
    Options {
        time_limit: Some(time_limit),
        // Presolve settles this model without a simplex; off, the solve builds its deadline.
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn check(method: &str, limit: f64, status: Status, objective: f64) {
    let unlimited = limit.is_nan() || limit > 0.0;
    if unlimited {
        assert_eq!(status, Status::Optimal, "{method} at {limit}");
    }
    if status == Status::Optimal {
        assert!(
            (objective - 49.0 / 6.0).abs() < 1e-9,
            "{method} at {limit}: {objective}"
        );
    }
}

const LIMITS: [f64; 4] = [-1.0, f64::NAN, f64::INFINITY, 1e18];

#[test]
fn the_simplex_takes_any_time_limit() {
    let lp = knapsack();
    for limit in LIMITS.into_iter().chain([f64::NEG_INFINITY, f64::MAX]) {
        let sol = simplex::solve(&lp, &opts(limit));
        check("simplex", limit, sol.status, sol.objective);
    }
}

#[test]
fn the_interior_point_method_takes_any_time_limit() {
    let lp = knapsack();
    for limit in LIMITS.into_iter().chain([f64::NEG_INFINITY, f64::MAX]) {
        let sol = ipm::solve(&lp, &opts(limit), &IpmOptions::default());
        check("ipm", limit, sol.status, sol.objective);
    }
}
