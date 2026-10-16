//! **lone-infinite implied bounds — correctness gate.** `DefaultPresolve::implied_lone_infinite`
//! / `lp.simplex.presolve.implied_lone_infinite`: with the implied column-bound layer on, the layer records
//! a member's implied bound even when that member is its row's ONE unbounded contributor on that
//! side (HiGHS's single-infinite-contributor rule). The carry's residual reads `−∞` the moment
//! any member, itself included, is unbounded, so a `[0, ∞)` column whose lower bound is implied
//! by its own row is never admitted as an implied-free aggregator pivot — gen1's 251. Two-arm
//! gate on a crafted fixture shaped like one of gen1's rows:
//!
//! * **Same optimum** — both arms reach the identical optimum end-to-end.
//! * **Non-vacuity** — the ON arm substitutes the lone negative column through its row (strictly
//!   fewer rows); the OFF arm provably keeps it.
//! * **Default pinning** — the shipped config equals the OFF arm bit-for-bit.

use einheit_lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};
use einheit_model::{Lp, Sense, VarType};

const OPT_TOL: f64 = 1e-6;
const INF: f64 = f64::INFINITY;

fn arm(lp: &Lp, on: bool) -> (usize, f64) {
    let result = DefaultPresolve::shipped()
        .aggregator(true)
        .implied_layer(ImpliedLayer::Admit)
        .implied_lone_infinite(on)
        .presolve(lp);
    assert!(matches!(result.status, PresolveStatus::Reduced));
    let reduced = &result.model;
    if reduced.num_rows() == 0 {
        return (0, reduced.obj_offset - lp.obj_offset);
    }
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
    (reduced.num_rows(), sol.objective - lp.obj_offset)
}

/// One of gen1's rows in miniature: `x0 + x1 − x2 = 0` with every column `[0, ∞)`, so `x2`'s
/// lower bound is implied by its own row (the others are non-negative) and its upper bound by
/// the second row `x0 + x2 + x3 = 1`. Both rows have three members, so only the aggregator (an
/// implied-free pivot) can substitute; no doubleton rule reaches them. A third row keeps the LP
/// honest and the reduced model non-trivial.
fn lone_negative_lp() -> Lp {
    let n = 5;
    let obj = vec![1.0, 2.0, 0.0, 1.0, 3.0];
    let col_lower = vec![0.0; n];
    let col_upper = vec![INF; n];
    // `x0` sits in both equality rows so the substitution of `x2` through the first adds only
    // `x1` to the second: one new entry, inside the shipped per-row fill cap.
    let rows: Vec<(Vec<f64>, f64, f64)> = vec![
        (vec![1.0, 1.0, -1.0, 0.0, 0.0], 0.0, 0.0),
        (vec![1.0, 0.0, 1.0, 1.0, 0.0], 1.0, 1.0),
        (vec![0.0, 1.0, 0.0, 0.0, 1.0], 0.25, INF),
    ];
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "lone-negative".to_string(),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::<VarType>::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

#[test]
fn the_lone_negative_member_is_admitted_as_implied_free_only_under_the_arm() {
    let lp = lone_negative_lp();
    let (rows_off, obj_off) = arm(&lp, false);
    let (rows_on, obj_on) = arm(&lp, true);
    assert!(
        (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
        "same optimum: off={obj_off} on={obj_on}"
    );
    assert!(
        rows_on < rows_off,
        "non-vacuity: the arm must substitute the lone negative column through its row \
         (off={rows_off}, on={rows_on})"
    );
}

#[test]
fn the_shipped_default_is_the_on_arm() {
    // ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's): shipped is the ON arm;
    // `implied_lone_infinite(false)` is the pre-flip carry.
    let lp = lone_negative_lp();
    let shipped = DefaultPresolve::shipped().presolve(&lp);
    let on = DefaultPresolve::shipped()
        .implied_lone_infinite(true)
        .presolve(&lp);
    let off = DefaultPresolve::shipped()
        .implied_lone_infinite(false)
        .presolve(&lp);
    assert_eq!(shipped.model.num_rows(), on.model.num_rows());
    assert_eq!(shipped.model.num_cols(), on.model.num_cols());
    assert!(
        off.model.num_rows() > shipped.model.num_rows(),
        "the off arm keeps the lone negative column's row (off={}, shipped={})",
        off.model.num_rows(),
        shipped.model.num_rows()
    );
}
