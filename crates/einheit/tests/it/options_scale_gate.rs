//! `Options::scale` is honoured by the library `solve` entry —.
//!
//! The residual-gated geometric-mean scaling was promoted default-on and pinned as the carry,
//! but only the CLI ever read the flag: `einheit::lp::solve` ignored it, so the Python bindings and
//! einheit-mip's root LP silently solved unscaled while `Options::default()` claimed the carry.
//! These arms pin the mechanism, not an instance: a model whose coefficient spread the gate
//! accepts must come back with [`Solution::scaling_applied`] set through `solve`, must not through
//! `solve` with the flag off or through the raw `solve_with_basis` entry, and the optimum must not move.
//! A well-balanced model is the non-vacuity control — the scaler declines and the flag stays off.

use einheit::lp::SparseLu;
use einheit::lp::simplex::{Options, solve, solve_with_basis};
use einheit::lp::solution::Status;
use einheit::model::Model;
use einheit::model::ModelBuilder;

/// `min x0 + x1 + x2` over three rows that share the columns but not the row scale:
/// `1e3·(x0 + x1 + x2) ≥ 3e3`, `1e-3·(x0 + 2x1 + x2) ≥ 4e-3`, `x0 + x1 + 2x2 ≥ 4`, `x ≥ 0`.
/// The entries span six orders of magnitude, far past the scaler's `NO_SCALE_RANGE`, and the
/// imbalance is cleanly row-separable, so one geometric pass lands every entry within a factor of
/// two of 1 and the residual gate accepts. Every row has three entries, so presolve (on by default)
/// keeps the model — a diagonal would be folded into bounds and hand the scaler nothing. The first
/// row forces `Σx ≥ 3` and the objective is `Σx`, so the optimum is 3 in original units.
fn badly_scaled() -> Model {
    let mut b = ModelBuilder::new().named("scale-gate-1837");
    let x: Vec<_> = (0..3)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    b.add_constraint(
        "r0",
        &[(x[0], 1e3), (x[1], 1e3), (x[2], 1e3)],
        3e3,
        f64::INFINITY,
    );
    b.add_constraint(
        "r1",
        &[(x[0], 1e-3), (x[1], 2e-3), (x[2], 1e-3)],
        4e-3,
        f64::INFINITY,
    );
    b.add_constraint(
        "r2",
        &[(x[0], 1.0), (x[1], 1.0), (x[2], 2.0)],
        4.0,
        f64::INFINITY,
    );
    b.build().expect("the badly scaled model builds")
}

/// The same rows with unit row scales — already balanced, so the scaler must decline.
fn balanced() -> Model {
    let mut b = ModelBuilder::new().named("scale-gate-1837-balanced");
    let x: Vec<_> = (0..3)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    b.add_constraint(
        "r0",
        &[(x[0], 1.0), (x[1], 1.0), (x[2], 1.0)],
        3.0,
        f64::INFINITY,
    );
    b.add_constraint(
        "r1",
        &[(x[0], 1.0), (x[1], 2.0), (x[2], 1.0)],
        4.0,
        f64::INFINITY,
    );
    b.add_constraint(
        "r2",
        &[(x[0], 1.0), (x[1], 1.0), (x[2], 2.0)],
        4.0,
        f64::INFINITY,
    );
    b.build().expect("the balanced model builds")
}

#[test]
fn the_default_solve_honours_options_scale() {
    let lp = badly_scaled();
    let opts = Options::default();
    assert!(
        opts.scale,
        "scaling is the carry default — this test pins that it is reachable"
    );
    let sol = solve(&lp, &opts);
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        sol.scaling_applied,
        "`solve` with the default options must scale a model the gate accepts; the flag \
         being set but the library ignoring it is exactly the defect"
    );
    assert!(
        (sol.objective - 3.0).abs() < 1e-6,
        "objective {} != 3",
        sol.objective
    );
    let total: f64 = sol.x.iter().sum();
    assert!(
        (total - 3.0).abs() < 1e-6 && sol.x.iter().all(|&v| v >= -1e-9),
        "x = {:?} is not an unscaled, feasible optimum in original units",
        sol.x
    );
}

#[test]
fn scale_off_and_the_raw_entry_never_scale_and_reach_the_same_optimum() {
    let lp = badly_scaled();
    let off = Options {
        scale: false,
        ..Options::default()
    };
    let unscaled = solve(&lp, &off);
    assert_eq!(unscaled.status, Status::Optimal);
    assert!(
        !unscaled.scaling_applied,
        "scale=false must leave the model untouched"
    );
    let raw = solve_with_basis(&lp, &Options::default(), SparseLu::new(lp.num_rows()));
    assert_eq!(raw.status, Status::Optimal);
    assert!(
        !raw.scaling_applied,
        "solve_with_basis is a raw strategy entry: it never scales"
    );
    let scaled = solve(&lp, &Options::default());
    assert!(scaled.scaling_applied);
    assert!(
        (scaled.objective - unscaled.objective).abs() < 1e-6,
        "a same-optimum path change (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)): scaled {} vs unscaled {}",
        scaled.objective,
        unscaled.objective
    );
}

#[test]
fn a_balanced_model_declines_scaling_so_the_flag_is_not_vacuous() {
    let sol = solve(&balanced(), &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        !sol.scaling_applied,
        "the residual gate must decline an already-balanced matrix — otherwise `scaling_applied` \
         would read true on every solve and pin nothing"
    );
}
