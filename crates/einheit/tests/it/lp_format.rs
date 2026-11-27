//! Parser tests for [`einheit::model::lp_format::parse_lp`] (CPLEX LP format).
//!
//! The reader produces the **same** canonical [`Model`] as [`einheit::model::mps::parse_mps`], so the
//! tests check two things:
//!
//! * **Hand-known models** — tiny LP-format files whose parsed [`Model`] is worked out by hand:
//!   objective sense + coefficients, the two-sided row windows (`<=`, `>=`, `=`, ranged), and the
//!   column bounds (`Bounds` forms, `free`, `Binary`). Each also *solves* to its known optimum, so
//!   a structural misread surfaces as a wrong value.
//! * **MPS ↔ LP round-trip** — the same model written in both formats parses to the same matrix,
//!   objective, and bounds (the formats differ only in incidental names).
//! * **Errors** — malformed input fails with a line-tagged [`einheit::model::lp_format::LpError`],
//!   never a silent misread.

use crate::common;

use common::{assert_close, column, fixture};
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::Status;
use einheit::lp::{Model, Sense};
use einheit::model::VarType;
use einheit::model::lp_format::parse_lp;
use einheit::model::mps::parse_mps;

const INF: f64 = f64::INFINITY;
const TOL: f64 = 1e-9;

/// The objective sense, coefficients, row windows, and column boxes of a small max LP, plus a solve
/// to its hand-known optimum (12 at (4,0)).
#[test]
fn maximize_example_parses_and_solves() {
    let text = "\
\\ max 3 x1 + 2 x2  s.t.  x1 + x2 <= 4,  x1 + 3 x2 <= 6
Maximize
 obj: 3 x1 + 2 x2
Subject To
 c1: x1 + x2 <= 4
 c2: x1 + 3 x2 <= 6
Bounds
 0 <= x1 <= 10
 x2 >= 0
End
";
    let lp = parse_lp(text).expect("parse");
    assert_eq!(lp.sense, Sense::Maximize);
    assert_eq!(lp.num_rows(), 2);
    assert_eq!(lp.num_cols(), 2);
    assert_eq!(lp.col_names, ["x1", "x2"]);
    assert_eq!(lp.row_names, ["c1", "c2"]);
    assert_eq!(lp.obj, [3.0, 2.0]);
    assert_eq!(lp.row_lower, [-INF, -INF]);
    assert_eq!(lp.row_upper, [4.0, 6.0]);
    assert_eq!(lp.col_lower, [0.0, 0.0]);
    assert_eq!(lp.col_upper, [10.0, INF]);

    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 12.0, TOL, "max 3x1+2x2");
}

/// Equality rows, negative coefficients, and implicit `+` between terms; finite column bounds.
/// min -x - 2y  s.t.  x + y = 10,  0<=x<=6, 0<=y<=8  ->  -18 at (2, 8).
#[test]
fn equality_negative_coeffs_and_bounds() {
    let text = "\
Minimize
 -x - 2 y
Subject To
 x + y = 10
Bounds
 x <= 6
 y <= 8
End
";
    let lp = parse_lp(text).expect("parse");
    assert_eq!(lp.sense, Sense::Minimize);
    assert_eq!(lp.obj, [-1.0, -2.0]);
    assert_eq!(lp.row_lower, [10.0]);
    assert_eq!(lp.row_upper, [10.0]);
    assert_eq!(lp.col_upper, [6.0, 8.0]);

    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, -18.0, TOL, "min -x-2y s.t. x+y=10");
}

/// A number with a signed exponent (`8.73e-5`, `1E+3`) is one number, wherever it stands: as a
/// right-hand side, a coefficient, a bound, or an objective coefficient. The tokenizer once cut it at
/// the exponent's sign, so `8.73e-5` read as `8.73e` and the file failed to parse; energy-model
/// writers print values this way.
#[test]
fn a_signed_exponent_stays_inside_its_number() {
    let text = "\
Minimize
 obj: 2.5e-1 x + 1E+0 y
Subject To
 c1: 2e-3 x + y >= 8.73e-5
 c2: x - 1.5E+2 y <= 1e+3
Bounds
 x <= 4e-1
 y <= 2E+1
End
";
    let lp = parse_lp(text).expect("parse");
    assert_eq!(lp.obj, [0.25, 1.0]);
    assert_eq!(lp.row_lower, [8.73e-5, -INF]);
    assert_eq!(lp.row_upper, [INF, 1e3]);
    assert_eq!(lp.col_upper, [0.4, 20.0]);
    assert_eq!(
        column(&lp, 0),
        std::collections::BTreeMap::from([(0, 2e-3), (1, 1.0)])
    );
    assert_eq!(
        column(&lp, 1),
        std::collections::BTreeMap::from([(0, 1.0), (1, -150.0)])
    );
}

/// A name that ends in `e` is still a name: `xe-3` is `xe` minus 3 only where a number cannot
/// start, so `2 xe - y` reads two columns and no exponent.
#[test]
fn a_name_ending_in_e_does_not_open_an_exponent() {
    let text = "\
Minimize
 obj: xe + y
Subject To
 c1: 2 xe-y >= 1
End
";
    let lp = parse_lp(text).expect("parse");
    assert_eq!(lp.obj, [1.0, 1.0]);
    assert_eq!(column(&lp, 0), std::collections::BTreeMap::from([(0, 2.0)]));
    assert_eq!(
        column(&lp, 1),
        std::collections::BTreeMap::from([(0, -1.0)])
    );
}

/// A ranged row `2 <= x + y <= 5` (both `<=` and the reversed `>=` spelling) and a free variable.
#[test]
fn ranged_rows_and_free_var() {
    let le = parse_lp("Minimize\n y\nSubject To\n r: 2 <= x + y <= 5\nBounds\n x <= 1\nEnd\n")
        .expect("parse <=");
    assert_eq!(le.row_lower, [2.0]);
    assert_eq!(le.row_upper, [5.0]);

    // The reversed spelling `5 >= x + y >= 2` is the same window [2, 5].
    let ge =
        parse_lp("Maximize\n y\nSubject To\n r: 5 >= x + y >= 2\nBounds\n x <= 1\n y <= 3\nEnd\n")
            .expect("parse >=");
    assert_eq!(ge.row_lower, [2.0]);
    assert_eq!(ge.row_upper, [5.0]);

    // free variable -> (-inf, +inf).
    let fr = parse_lp("Minimize\n x\nSubject To\n c: x + y >= 1\nBounds\n x free\nEnd\n")
        .expect("parse free");
    let xj = fr.col_names.iter().position(|c| c == "x").unwrap();
    assert_eq!(fr.col_lower[xj], -INF);
    assert_eq!(fr.col_upper[xj], INF);
}

/// A row whose expression opens with an explicit coefficient (`+2 y +3 x <= 300`) is a
/// SINGLE-SIDED row, not the lower bound of a ranged one — and the row after it is its own row.
///
/// The splitter decides how many relations a statement may hold from its first non-label token. A
/// leading value used to be read as "this is `lo rel expr rel hi`", which spends a budget of two
/// relations on a row that has one, so the statement ran on and swallowed the following row. The
/// first row's own terms were then handed to the ranged branch as its lower bound, which is why
/// the symptom was a parse error on a well-formed line rather than a wrong model.
///
/// Pinned on the MECHANISM — a bare leading coefficient followed by a second row — because that is
/// what any writer emitting explicit coefficients produces, `lp-solvers` (good_lp's serializer)
/// among them. Two rows is the smallest model that shows it: with one row the budget overrun runs
/// off the end of the block and the misread cannot be seen.
#[test]
fn leading_coefficient_does_not_open_a_ranged_row() {
    let text = "\
Maximize
  obj: +90 b +160 d
Subject To
  c0: +2 b +3 d <= 300
  c1: +1 b +2 d <= 180
Bounds
  0 <= d
  0 <= b
End
";
    let lp = parse_lp(text).expect("two rows with explicit leading coefficients");

    // Two rows, each single-sided — not one ranged row.
    assert_eq!(lp.row_lower, [-INF, -INF]);
    assert_eq!(lp.row_upper, [300.0, 180.0]);

    let b = lp
        .col_names
        .iter()
        .position(|c| c == "b")
        .expect("column b");
    let d = lp
        .col_names
        .iter()
        .position(|c| c == "d")
        .expect("column d");
    assert_close(lp.obj[b], 90.0, TOL, "obj coefficient of b");
    assert_close(lp.obj[d], 160.0, TOL, "obj coefficient of d");

    // And it solves to the hand-known optimum: 15000 at (d, b) = (60, 60).
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, 15_000.0, 1e-6, "objective");
    assert_close(sol.x[d], 60.0, 1e-6, "desks");
    assert_close(sol.x[b], 60.0, 1e-6, "bookcases");
}

/// The disambiguation above must not cost the genuine ranged row its second relation: `2 <= x + y
/// <= 5` still opens with a value, and there a relation really does follow it. Guards the fix
/// against being "simplified" back into reading every leading value as a plain coefficient.
#[test]
fn ranged_row_still_parses_beside_a_leading_coefficient_row() {
    let lp = parse_lp(
        "Minimize\n obj: +1 x +1 y\nSubject To\n r: 2 <= x + y <= 5\n c: +3 x +1 y >= 4\nEnd\n",
    )
    .expect("a ranged row followed by a coefficient-led row");

    assert_eq!(lp.row_lower.len(), 2);
    assert_eq!(lp.row_lower[0], 2.0);
    assert_eq!(lp.row_upper[0], 5.0);
    assert_eq!(lp.row_lower[1], 4.0);
    assert_eq!(lp.row_upper[1], INF);
}

/// `Binary` gives a `[0, 1]` box and `VarType::Binary`; `General` records `VarType::Integer` but
/// leaves the column's bounds alone — the LP relaxation stays unchanged.
#[test]
fn binary_and_general_sections() {
    let lp = parse_lp(
        "Maximize\n z + b + g\nSubject To\n c: z + b + g <= 10\nBounds\n z <= 4\nBinary\n b\nGeneral\n g\nEnd\n",
    )
    .expect("parse");
    let b = lp.col_names.iter().position(|c| c == "b").unwrap();
    let g = lp.col_names.iter().position(|c| c == "g").unwrap();
    let z = lp.col_names.iter().position(|c| c == "z").unwrap();
    assert_eq!(lp.col_lower[b], 0.0, "binary lower");
    assert_eq!(lp.col_upper[b], 1.0, "binary upper");
    assert_eq!(lp.col_type[b], VarType::Binary);
    // General var keeps the default [0, +inf) box (bounds unchanged); only its type is recorded.
    assert_eq!(lp.col_lower[g], 0.0);
    assert_eq!(lp.col_upper[g], INF);
    assert_eq!(lp.col_type[g], VarType::Integer);
    assert_eq!(lp.col_type[z], VarType::Continuous);
    assert_eq!(lp.num_integer_vars(), 2);
}

/// Operator aliases (`=<`, `=>`), `s.t.` section alias, auto-named constraints, and `-inf` bounds.
#[test]
fn operator_and_section_aliases() {
    let lp = parse_lp("Min\n x\ns.t.\n x =< 9\n x => 3\nBounds\n x >= -inf\nEnd\n").expect("parse");
    assert_eq!(lp.num_rows(), 2);
    // Two unnamed rows get auto names c1, c2.
    assert_eq!(lp.row_names, ["c1", "c2"]);
    assert_eq!(lp.row_upper[0], 9.0);
    assert_eq!(lp.row_lower[1], 3.0);
    assert_eq!(lp.col_lower[0], -INF, "x >= -inf");
}

/// The same model in MPS and LP format must parse to the same matrix, objective, sense, and bounds
/// (names differ by format and are not compared).
#[test]
fn mps_lp_round_trip_same_model() {
    let from_mps = parse_mps(&fixture("maximize.mps")).expect("maximize.mps");
    let lp_text = "\
Maximize
 profit: 3 x + 2 y
Subject To
 c1: x + y <= 4
 c2: x + 3 y <= 6
End
";
    let from_lp = parse_lp(lp_text).expect("lp parse");
    assert_same_program(&from_mps, &from_lp);
}

/// Assert two [`Model`]s describe the same program: same sense, objective, bounds, and matrix content
/// (compared per column via the `row -> value` map so CSC ordering is irrelevant). Names are not
/// compared — MPS and LP carry different incidental labels for the same model.
#[track_caller]
fn assert_same_program(a: &Model, b: &Model) {
    assert_eq!(a.sense, b.sense, "sense");
    assert_eq!(a.num_cols(), b.num_cols(), "n");
    assert_eq!(a.num_rows(), b.num_rows(), "m");
    assert_eq!(a.obj, b.obj, "objective");
    assert_eq!(a.col_lower, b.col_lower, "col_lower");
    assert_eq!(a.col_upper, b.col_upper, "col_upper");
    assert_eq!(a.row_lower, b.row_lower, "row_lower");
    assert_eq!(a.row_upper, b.row_upper, "row_upper");
    for j in 0..a.num_cols() {
        assert_eq!(column(a, j), column(b, j), "column {j} content");
    }
}

// --- error handling: malformed input fails with a located error, never a silent misread. ---

#[test]
fn missing_objective_keyword_errors() {
    let err = parse_lp("x + y <= 4\nEnd\n").expect_err("must error");
    assert!(err.message.contains("objective keyword"), "got: {err}");
}

#[test]
fn constraint_without_relation_errors() {
    let err = parse_lp("Minimize\n x\nSubject To\n x + y\nEnd\n").expect_err("must error");
    assert!(err.message.contains("no relation"), "got: {err}");
    assert!(err.line.is_some(), "error should be line-tagged");
}

#[test]
fn empty_model_errors() {
    let err = parse_lp("Minimize\nEnd\n").expect_err("must error");
    assert!(err.message.contains("empty model"), "got: {err}");
}

#[test]
fn bad_rhs_number_errors() {
    let err =
        parse_lp("Minimize\n x\nSubject To\n x <= notanumber\nEnd\n").expect_err("must error");
    assert!(err.line.is_some(), "error should be line-tagged: {err}");
}

/// A duplicate constraint name must fail with a located error that names the offender.
/// The parser explicitly emits `"duplicate constraint name"` — exercise that path.
#[test]
fn duplicate_constraint_name_errors() {
    let text = "\
Minimize
 x
Subject To
 c1: x >= 1
 c1: x <= 5
End
";
    let err = parse_lp(text).expect_err("must error on duplicate name");
    assert!(
        err.message.contains("duplicate"),
        "expected 'duplicate' in error, got: {err}"
    );
    assert!(err.line.is_some(), "error should be line-tagged: {err}");
}

// --- integrality ---------------------------------------------------------------------------

/// A pure LP (no integrality section) parses to an all-continuous `col_type`.
#[test]
fn lp_without_integrality_is_all_continuous() {
    let text = "\
Minimize
 x + y
Subject To
 c1: x + y >= 1
End
";
    let lp = parse_lp(text).expect("parse");
    assert_eq!(lp.col_type, vec![VarType::Continuous; lp.num_cols()]);
    assert!(!lp.has_integer_vars());
}
