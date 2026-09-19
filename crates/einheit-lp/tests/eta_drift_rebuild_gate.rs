//! The drift-triggered rebuild (`Options::eta_drift_rebuild`, default off): a solve with the arm
//! reaches the shipped optimum, reports how many rebuilds the periodic resync's drift asked for,
//! and the carry's default is untouched.

use einheit_lp::builder::LpBuilder;
use einheit_lp::model::{Lp, Sense};
use einheit_lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit_lp::solution::Status;

fn shipped() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn kinds() -> Lp {
    let mut b = LpBuilder::new().named("ETA_DRIFT_KINDS");
    b.sense(Sense::Minimize);
    let x = b.add_var("x", 1.0, 0.0, 3.0);
    let y = b.add_var("y", 2.0, 0.0, 3.0);
    let z = b.add_var("z", 3.0, 0.0, 3.0);
    let w = b.add_var("w", 1.0, 1.0, 1.0);
    b.add_constraint("eq", &[(x, 1.0), (y, 1.0), (z, 1.0), (w, 1.0)], 4.0, 4.0);
    b.add_constraint("ge", &[(x, 1.0), (y, -1.0)], -1.0, f64::INFINITY);
    b.add_constraint("le", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 3.0);
    b.add_constraint("rg", &[(x, 1.0), (w, 1.0)], 0.5, 5.0);
    b.build().expect("valid")
}

/// A chain of coupled rows long enough for a few hundred pivots and several periodic resyncs.
fn staircase(blocks: usize) -> Lp {
    let mut b = LpBuilder::new().named("ETA_DRIFT_STAIRCASE");
    b.sense(Sense::Minimize);
    let mut prev = None;
    for k in 0..blocks {
        let x = b.add_var(format!("x{k}"), 1.0 + (k % 7) as f64 * 0.25, 0.0, 10.0);
        let y = b.add_var(format!("y{k}"), 2.0 - (k % 5) as f64 * 0.1, 0.0, 10.0);
        let s = b.add_var(format!("s{k}"), 0.5, 0.0, f64::INFINITY);
        let mut row = vec![(x, 1.0), (y, 1.0), (s, -1.0)];
        if let Some(p) = prev {
            row.push((p, -0.5));
        }
        b.add_constraint(
            format!("d{k}"),
            &row,
            1.0 + (k % 3) as f64,
            1.0 + (k % 3) as f64,
        );
        b.add_constraint(
            format!("c{k}"),
            &[(x, 2.0), (y, 1.0)],
            f64::NEG_INFINITY,
            6.0 + (k % 4) as f64,
        );
        prev = Some(s);
    }
    b.build().expect("valid")
}

fn same_optimum(lp: &Lp, what: &str) {
    let a = solve(lp, &shipped());
    let b = solve(
        lp,
        &Options {
            eta_drift_rebuild: true,
            ..shipped()
        },
    );
    assert_eq!(a.status, Status::Optimal, "{what}: shipped");
    assert_eq!(b.status, Status::Optimal, "{what}: drift-triggered rebuild");
    assert!(
        (a.objective - b.objective).abs() <= 1e-7 * (1.0 + a.objective.abs()),
        "{what}: {} vs {}",
        a.objective,
        b.objective
    );
    assert_eq!(
        a.drift_refactorizes, 0,
        "{what}: the carry never asks on drift"
    );
    assert!(
        b.refactorizes <= a.refactorizes.max(1) * 2 + 2,
        "{what}: a requested rebuild is cleared by the rebuild — the arm does not refactorize every pivot ({} against {})",
        b.refactorizes,
        a.refactorizes
    );
}

#[test]
fn the_arm_reaches_the_shipped_optimum_on_every_dual_column_kind() {
    same_optimum(&kinds(), "kinds");
}

#[test]
fn the_arm_reaches_the_shipped_optimum_on_a_long_staircase() {
    same_optimum(&staircase(300), "staircase");
}

#[test]
fn the_carry_keeps_the_count_budget_and_the_arm_is_off() {
    let opts = Options::default();
    assert!(!opts.eta_drift_rebuild);
}
