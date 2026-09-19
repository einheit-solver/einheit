//! The eta-walk work clock (`Options::eta_work_clock`, default off): a solve with the clock armed
//! reaches the shipped optimum, the clock fires where a small `RHO` says the walk has outgrown the
//! factor, never fires where a huge one says it has not, and the carry's default is untouched.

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

fn armed(rho: f64) -> Options {
    Options {
        eta_work_clock: Some(rho),
        ..shipped()
    }
}

fn kinds() -> Lp {
    let mut b = LpBuilder::new().named("ETA_CLOCK_KINDS");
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

/// A chain of coupled rows long enough for a few hundred pivots and several rebuilds.
fn staircase(blocks: usize) -> Lp {
    let mut b = LpBuilder::new().named("ETA_CLOCK_STAIRCASE");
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

fn same_optimum(lp: &Lp, rho: f64, what: &str) -> (u64, u64) {
    let a = solve(lp, &shipped());
    let b = solve(lp, &armed(rho));
    assert_eq!(a.status, Status::Optimal, "{what}: shipped");
    assert_eq!(b.status, Status::Optimal, "{what}: work clock at {rho}");
    assert!(
        (a.objective - b.objective).abs() <= 1e-7 * (1.0 + a.objective.abs()),
        "{what}: {} vs {}",
        a.objective,
        b.objective
    );
    assert_eq!(
        a.work_clock_refactorizes, 0,
        "{what}: the carry's clock is disarmed"
    );
    (b.work_clock_refactorizes, b.refactorizes)
}

#[test]
fn the_clock_reaches_the_shipped_optimum_on_every_dual_column_kind() {
    same_optimum(&kinds(), 1.0, "kinds");
}

#[test]
fn a_small_rho_fires_the_clock_on_a_long_staircase_at_the_shipped_optimum() {
    let (trips, rebuilds) = same_optimum(&staircase(300), 0.5, "staircase");
    assert!(
        trips >= 1,
        "the clock never fired at RHO 0.5 ({rebuilds} rebuilds)"
    );
    assert!(
        trips <= rebuilds,
        "trips {trips} exceed rebuilds {rebuilds}"
    );
}

#[test]
fn a_huge_rho_never_fires_and_the_chain_runs_to_the_guard() {
    let (trips, _) = same_optimum(&staircase(300), 1e12, "staircase");
    assert_eq!(trips, 0, "the clock fired at RHO 1e12");
}

#[test]
fn the_carry_is_disarmed() {
    assert!(Options::default().eta_work_clock.is_none());
}
