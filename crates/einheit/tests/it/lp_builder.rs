//! Acceptance test for the native [`ModelBuilder`](einheit::model::ModelBuilder): a model
//! built in code is **identical** to the same model parsed from MPS — same matrix (CSC), bounds,
//! names, sense, and objective offset — and solves to the same optimum. This is the contract that
//! lets the bindings and bridges stop hand-assembling CSC or round-tripping through files.

use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::Status;
use einheit::model::ModelBuilder;
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;
const NEG_INF: f64 = f64::NEG_INFINITY;

/// Assert two [`Model`]s are field-for-field equal (the model has no `PartialEq`; this is the
/// "builder == parsed" contract spelled out). `f64` vectors compare exactly: the builder copies
/// values through unchanged, so the parsed and built models must match to the bit.
#[track_caller]
fn assert_lp_eq(built: &Model, parsed: &Model) {
    assert_eq!(built.name, parsed.name, "name");
    assert_eq!(built.sense, parsed.sense, "sense");
    assert_eq!(built.obj, parsed.obj, "obj");
    assert_eq!(built.obj_offset, parsed.obj_offset, "obj_offset");
    assert_eq!(built.col_ptr, parsed.col_ptr, "col_ptr");
    assert_eq!(built.row_idx, parsed.row_idx, "row_idx");
    assert_eq!(built.val, parsed.val, "val");
    assert_eq!(built.col_lower, parsed.col_lower, "col_lower");
    assert_eq!(built.col_upper, parsed.col_upper, "col_upper");
    assert_eq!(built.row_lower, parsed.row_lower, "row_lower");
    assert_eq!(built.row_upper, parsed.row_upper, "row_upper");
    assert_eq!(built.col_names, parsed.col_names, "col_names");
    assert_eq!(built.row_names, parsed.row_names, "row_names");
}

/// A small MPS whose parse is the reference the builder must reproduce. Two structural columns
/// `x, y`; a `≤` row `c1`, a `≥` row `c2`, an `=` row `c3`; an objective constant via the obj-row
/// RHS (`obj_offset = −rhs`); `y` boxed `[0, 4]`.
const REFERENCE_MPS: &str = "\
NAME          REF
ROWS
 N  cost
 L  c1
 G  c2
 E  c3
COLUMNS
    x         cost           2.0   c1             1.0
    x         c2             1.0   c3             1.0
    y         cost           3.0   c1             1.0
    y         c2             2.0   c3             1.0
RHS
    rhs       cost          -5.0   c1             4.0
    rhs       c2             1.0   c3             3.0
BOUNDS
 UP BND       y              4.0
ENDATA
";

/// Build the same model REFERENCE_MPS describes, in the same column/row order so the CSC matches.
/// Objective offset is `+5.0` because MPS reads `obj = cᵀx − rhs_obj` and the obj-row RHS is `−5`.
fn build_reference() -> Model {
    let mut b = ModelBuilder::new().named("REF");
    // sense defaults to Minimize (no OBJSENSE in the MPS).
    b.objective_offset(5.0);
    // Columns in MPS order: x (default box [0, ∞)), y (UP 4 → [0, 4]).
    let x = b.add_var("x", 2.0, 0.0, INF);
    let y = b.add_var("y", 3.0, 0.0, 4.0);
    // Rows in MPS order. c1: x + y ≤ 4; c2: x + 2y ≥ 1; c3: x + y = 3.
    b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], NEG_INF, 4.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], 1.0, INF);
    b.add_constraint("c3", &[(x, 1.0), (y, 1.0)], 3.0, 3.0);
    b.build().expect("reference model is valid")
}

#[test]
fn builder_matches_parsed_mps_field_for_field() {
    let parsed = einheit::model::mps::parse_mps(REFERENCE_MPS).expect("reference MPS parses");
    let built = build_reference();
    assert_lp_eq(&built, &parsed);
}

#[test]
fn builder_and_parsed_mps_solve_to_the_same_optimum() {
    let parsed = einheit::model::mps::parse_mps(REFERENCE_MPS).expect("reference MPS parses");
    let built = build_reference();
    let opts = Options::default();

    let sp = solve(&parsed, &opts);
    let sb = solve(&built, &opts);

    assert_eq!(sp.status, Status::Optimal);
    assert_eq!(sb.status, Status::Optimal);
    assert!(
        (sp.objective - sb.objective).abs() <= 1e-9,
        "built vs parsed objective: {} vs {}",
        sb.objective,
        sp.objective
    );
}

#[test]
fn maximize_sense_round_trips_through_solve() {
    // The builder sets Sense::Maximize directly (no MPS needed). max 3x + 2y s.t. x + y ≤ 4,
    // x + 3y ≤ 6, x,y ≥ 0 → 12 at (4, 0).
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, INF);
    let y = b.add_var("y", 2.0, 0.0, INF);
    b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], NEG_INF, 4.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], NEG_INF, 6.0);
    let lp = b.build().unwrap();

    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        (sol.objective - 12.0).abs() <= 1e-9,
        "objective {}",
        sol.objective
    );
}
