//! **Bound propagation to a fixpoint — order gate.** One propagation sweep a presolve pass visits
//! the rows in index order, so a bound a later row tightens reaches an earlier row only on a later
//! pass, and only if another rule keeps the pass loop going: the reduced model then depends on the
//! order the rows are written in. `DefaultPresolve::propagation_fixpoint` repeats the sweep within
//! the pass until no bound tightens.
//!
//! The fixture is a small random LP found by search: written with its rows in one order it
//! presolves away entirely, with its rows reversed one sweep a pass leaves a row and two columns.
//! Under the fixpoint both orders presolve away, and every arm reaches the same optimum.

use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode};
use einheit::lp::solution::Status;
use einheit::lp::{Devex, SparseLu, simplex};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

use crate::common::fixture;

const OPT_TOL: f64 = 1e-6;
const OPTIMUM: f64 = 7.5;

const FIXTURE: &str = r#"NAME propagation-order
ROWS
 N obj
 E r0
 G r1
 L r2
 G r3
 G r4
 G r5
 L r6
 L r7
COLUMNS
    x0 obj 3.0
    x0 r2 1.0
    x0 r4 1.0
    x0 r7 -2.0
    x1 obj 2.0
    x1 r1 -1.0
    x1 r2 1.0
    x1 r7 -1.0
    x2 obj 3.0
    x2 r3 1.0
    x2 r4 -2.0
    x2 r5 2.0
    x3 obj 2.0
    x3 r1 -2.0
    x3 r6 3.0
    x4 obj 1.0
    x4 r0 2.0
    x4 r4 2.0
    x5 obj -1.0
    x5 r0 3.0
    x5 r2 -2.0
    x6 obj -1.0
    x6 r3 1.0
    x6 r6 -2.0
    x6 r7 3.0
RHS
    rhs r0 2.0
    rhs r1 0.0
    rhs r2 8.0
    rhs r3 3.0
    rhs r4 1.0
    rhs r5 3.0
    rhs r6 7.0
    rhs r7 8.0
BOUNDS
 UP bnd x0 20
 UP bnd x1 20
 UP bnd x2 10
 UP bnd x3 20
 UP bnd x4 20
 UP bnd x5 6
 UP bnd x6 10
ENDATA
"#;

/// The fixture with its `ROWS` section in reverse order (the objective row stays first).
fn reversed_rows(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.trim() == "N obj")
        .expect("objective row")
        + 1;
    let end = lines
        .iter()
        .position(|l| *l == "COLUMNS")
        .expect("COLUMNS section");
    let mut out: Vec<&str> = lines[..start].to_vec();
    out.extend(lines[start..end].iter().rev());
    out.extend(&lines[end..]);
    out.join("\n") + "\n"
}

/// Presolve one order under one setting: `(rows after, cols after, objective)`.
fn arm(lp: &Model, fixpoint: bool) -> (usize, usize, f64) {
    let result = DefaultPresolve::shipped()
        .propagation_fixpoint(fixpoint)
        .presolve(lp);
    assert!(matches!(result.status, PresolveStatus::Reduced));
    let reduced = &result.model;
    let objective = if reduced.num_rows() == 0 {
        reduced.obj_offset - lp.obj_offset
    } else {
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = simplex::solve_with_pricing(
            reduced,
            &opts,
            SparseLu::new(reduced.num_rows()),
            Devex::new(),
        );
        assert_eq!(sol.status, Status::Optimal);
        sol.objective - lp.obj_offset
    };
    (reduced.num_rows(), reduced.num_cols(), objective)
}

#[test]
fn one_sweep_a_pass_presolves_the_two_row_orders_differently() {
    // The fixture's premise: without the fixpoint, row order decides the reduced model.
    let forward = parse_mps(FIXTURE).expect("parse the fixture");
    let reversed = parse_mps(&reversed_rows(FIXTURE)).expect("parse the reversed fixture");
    let (rows_f, cols_f, obj_f) = arm(&forward, false);
    let (rows_r, cols_r, obj_r) = arm(&reversed, false);
    assert_ne!(
        (rows_f, cols_f),
        (rows_r, cols_r),
        "the fixture no longer shows the dependence"
    );
    assert!((obj_f - OPTIMUM).abs() <= OPT_TOL && (obj_r - OPTIMUM).abs() <= OPT_TOL);
}

#[test]
fn a_fixpoint_sweep_presolves_both_row_orders_alike() {
    let forward = parse_mps(FIXTURE).expect("parse the fixture");
    let reversed = parse_mps(&reversed_rows(FIXTURE)).expect("parse the reversed fixture");
    let (rows_f, cols_f, obj_f) = arm(&forward, true);
    let (rows_r, cols_r, obj_r) = arm(&reversed, true);
    assert_eq!(
        (rows_f, cols_f),
        (rows_r, cols_r),
        "row order still decides the reduced model"
    );
    assert_eq!(
        (rows_f, cols_f),
        (0, 0),
        "the fixpoint presolves the fixture away"
    );
    assert!(
        (obj_f - OPTIMUM).abs() <= OPT_TOL,
        "forward optimum {obj_f}"
    );
    assert!(
        (obj_r - OPTIMUM).abs() <= OPT_TOL,
        "reversed optimum {obj_r}"
    );
}

#[test]
fn a_fixpoint_sweep_reaches_the_same_optimum_on_the_roster() {
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "maximize.mps",
        "node-lp-root-sct2.mps",
    ] {
        let lp = parse_mps(&fixture(name)).unwrap();
        let (_, _, once) = arm(&lp, false);
        let (_, _, fixpoint) = arm(&lp, true);
        assert!(
            (once - fixpoint).abs() <= OPT_TOL * (1.0 + once.abs()),
            "{name}: same optimum: once={once} fixpoint={fixpoint}"
        );
    }
}
