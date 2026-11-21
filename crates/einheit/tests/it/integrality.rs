//! Integrality is a *model annotation only* — the LP relaxation must ignore it.
//!
//! The single load-bearing guarantee this file locks down: declaring variables `Integer`/`Binary`
//! changes **nothing** about the continuous solve. Solving a model is, by definition, solving its
//! LP relaxation; the [`VarType`] vector is inert until a branch-and-bound layer reads it. These
//! tests prove that on a model whose relaxation optimum is genuinely **fractional** (so a leak of
//! integrality into the solve would be visible), and check the [`Model`] integrality accessors.

use einheit::lp::simplex::{Options, solve};
use einheit::lp::{Model, Sense, Status};
use einheit::model::ModelBuilder;
use einheit::model::VarType;

/// `max x0 + x1` s.t. `2·x0 + 2·x1 ≤ 3`, both variables boxed in `[0, 1]`.
///
/// The LP relaxation optimum is `x0 + x1 = 1.5` (a fractional vertex, e.g. `(1, 0.5)`); the integer
/// optimum would be `1`. That 1.5-vs-1 gap is what makes an accidental integrality leak *observable*.
fn fractional_knapsack() -> Model {
    let mut b = ModelBuilder::new().named("frac-knap");
    b.sense(Sense::Maximize);
    let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
    let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x0, 2.0), (x1, 2.0)], f64::NEG_INFINITY, 3.0);
    b.build().expect("valid LP")
}

/// The relaxation of a model annotated with integer/binary types is **bit-identical** to the same
/// model left continuous — same status, same objective, same primal point. Integrality is inert.
#[test]
fn relaxation_is_identical_to_marker_stripped_model() {
    let opts = Options::default();

    // A: the model as a pure LP (canonical all-continuous col_type from the builder).
    let cont = fractional_knapsack();
    let a = solve(&cont, &opts);

    // B: the SAME model with both columns declared binary.
    let mut milp = fractional_knapsack();
    milp.col_type = vec![VarType::Binary, VarType::Binary];
    let b = solve(&milp, &opts);

    // C: the SAME model with the type vector left EMPTY (the "all continuous" sentinel).
    let mut empty = fractional_knapsack();
    empty.col_type = Vec::new();
    let c = solve(&empty, &opts);

    assert_eq!(a.status, Status::Optimal);
    assert_eq!(b.status, a.status, "integrality must not change the status");
    assert_eq!(c.status, a.status);

    // Objective bit-identical across all three (the relaxation never reads col_type).
    assert_eq!(
        b.objective.to_bits(),
        a.objective.to_bits(),
        "binary annotation changed the relaxation objective ({} vs {})",
        b.objective,
        a.objective
    );
    assert_eq!(c.objective.to_bits(), a.objective.to_bits());

    // Primal point identical too (same solve path — col_type is never consulted).
    assert_eq!(b.x, a.x, "binary annotation changed the primal point");
    assert_eq!(c.x, a.x);

    // Non-vacuity: the relaxation optimum really is fractional (1.5), NOT the integer optimum (1).
    // Without this, the identity above could hold trivially on an integral relaxation.
    assert!(
        (a.objective - 1.5).abs() < 1e-9,
        "expected the fractional relaxation optimum 1.5, got {}",
        a.objective
    );
    assert!(
        a.x.iter().any(|&v| (v.fract()).abs() > 1e-9),
        "expected a fractional vertex; got an integral point {:?} (test no longer distinguishes a leak)",
        a.x
    );
}

/// The [`Model`] integrality accessors read the `col_type` vector, tolerate the empty sentinel, and
/// count integer/binary columns.
#[test]
fn integrality_accessors() {
    let mut lp = fractional_knapsack();

    // Canonical all-continuous form from the builder.
    assert!(!lp.has_integer_vars());
    assert_eq!(lp.num_integer_vars(), 0);
    assert!(!lp.is_integer(0));
    assert!(!lp.is_integer(1));

    // Declare column 1 integer, column 0 binary.
    lp.col_type = vec![VarType::Binary, VarType::Integer];
    assert!(lp.has_integer_vars());
    assert_eq!(lp.num_integer_vars(), 2);
    assert!(lp.is_integer(0));
    assert!(lp.is_integer(1));

    // Mixed: one continuous.
    lp.col_type = vec![VarType::Continuous, VarType::Integer];
    assert_eq!(lp.num_integer_vars(), 1);
    assert!(!lp.is_integer(0));
    assert!(lp.is_integer(1));

    // The empty sentinel reads as all-continuous, and an out-of-range index is continuous.
    lp.col_type = Vec::new();
    assert!(!lp.has_integer_vars());
    assert_eq!(lp.num_integer_vars(), 0);
    assert!(!lp.is_integer(0));
    assert!(!lp.is_integer(99));
}

/// `VarType::is_integer` classifies the three kinds.
#[test]
fn var_type_is_integer() {
    assert!(!VarType::Continuous.is_integer());
    assert!(VarType::Integer.is_integer());
    assert!(VarType::Binary.is_integer());
    assert_eq!(VarType::default(), VarType::Continuous);
}
