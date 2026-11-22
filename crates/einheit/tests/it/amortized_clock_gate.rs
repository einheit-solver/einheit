//! The amortized refactorize clock (`Options::rebuild_amortized_clock`, default off): a solve with the
//! clock armed reaches the shipped optimum, and on a staircase whose cheap updates reach the count
//! budget the clock runs a chain past it and ends it there, and the solve never rebuilds more.

use einheit::lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::ModelBuilder;
use einheit::model::{Model, Sense};

/// The reference arm: the shipped dual solve with the clock disarmed explicitly.
fn shipped() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        rebuild_amortized_clock: false,
        ..Options::default()
    }
}

fn armed() -> Options {
    Options {
        rebuild_amortized_clock: true,
        ..shipped()
    }
}

fn kinds() -> Model {
    let mut b = ModelBuilder::new().named("AMORTIZED_CLOCK_KINDS");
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
fn staircase(blocks: usize) -> Model {
    let mut b = ModelBuilder::new().named("AMORTIZED_CLOCK_STAIRCASE");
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
        let rhs = 1.0 + (k % 3) as f64;
        b.add_constraint(format!("d{k}"), &row, rhs, rhs);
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

/// Solves both arms, asserts the same optimum, and returns the armed arm's (trips, rebuilds) and
/// the shipped arm's rebuilds.
fn same_optimum(lp: &Model, what: &str) -> (u64, u64, u64) {
    let a = solve(lp, &shipped());
    let b = solve(lp, &armed());
    assert_eq!(a.status, Status::Optimal, "{what}: shipped");
    assert_eq!(b.status, Status::Optimal, "{what}: amortized clock");
    assert!(
        (a.objective - b.objective).abs() <= 1e-7 * (1.0 + a.objective.abs()),
        "{what}: {} vs {}",
        a.objective,
        b.objective
    );
    assert_eq!(
        a.amortized_clock_refactorizes, 0,
        "{what}: a disarmed clock never fires"
    );
    (
        b.amortized_clock_refactorizes,
        b.refactorizes,
        a.refactorizes,
    )
}

#[test]
fn the_clock_reaches_the_shipped_optimum_on_every_dual_column_kind() {
    let (trips, _, _) = same_optimum(&kinds(), "kinds");
    assert_eq!(trips, 0, "a four-row solve never reaches the count budget");
}

#[test]
fn the_clock_lengthens_the_chains_on_a_long_staircase_at_the_shipped_optimum() {
    let (trips, rebuilds, shipped) = same_optimum(&staircase(1500), "staircase");
    assert!(
        trips >= 1,
        "no chain ran past the count budget ({rebuilds} rebuilds)"
    );
    assert!(
        rebuilds <= shipped,
        "armed {rebuilds} rebuilds against the shipped {shipped}"
    );
}
