//! **A cost presolve computes carries a running error bound too, and its sign is read against it.**
//!
//! Substituting a pivot column out moves its cost onto the columns it is replaced by:
//! `col_obj[dep] −= c_p · b/a_p`. A cost that cancels exactly in the model's decimal data comes back
//! as a residual of the order of the round-off of `c_p`, and when the substitution empties the dep
//! the empty-column rule reads that residual's sign. With costs near `2e10` the residual is
//! `~1e-6`: above the absolute `1e-9` the rule read signs against, so a free dep was left to the
//! simplex as a column with no rows and a cost above the dual tolerance, and the solve ended
//! `Unbounded` on a model whose objective is `0` at every feasible point. (A boxed dep was fixed at
//! the bound the residual favoured, which only moved the presolve's offset.) The cost now carries a
//! running bound on its error (`u·|c|` for the datum, propagated through every transfer), and a
//! cost inside twice its bound reads as zero, as a coefficient or a right-hand side does.
//!
//! The model: `min c_p·p + c_d·d` subject to `3p + d = 0`, both columns free, with
//! `c_p = 21000000002.1` and `c_d = 7000000000.7 = c_p/3` exactly in decimal.

use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, ModelBuilder};

const C_P: f64 = 21_000_000_002.1;
const C_D: f64 = 7_000_000_000.7;

fn model(c_d: f64) -> Model {
    let mut b = ModelBuilder::new();
    let p = b.add_var("p", C_P, f64::NEG_INFINITY, f64::INFINITY);
    let d = b.add_var("d", c_d, f64::NEG_INFINITY, f64::INFINITY);
    b.add_constraint("link", &[(p, 3.0), (d, 1.0)], 0.0, 0.0);
    b.build().unwrap()
}

fn solved(lp: &Model, presolve: PresolveMode) -> (Status, f64) {
    let s = solve(
        lp,
        &Options {
            presolve,
            ..Options::default()
        },
    );
    (s.status, s.objective)
}

/// Non-vacuity: the residual the substitution leaves is above the old absolute floor and above
/// the dual tolerance, and inside the error bound the transfer carries.
#[test]
fn the_cancelled_cost_leaves_a_residual_above_the_absolute_floor() {
    let residual = C_D - C_P * (1.0 / 3.0);
    assert!(residual.abs() > 1e-7, "residual {residual:e}");
    assert!(
        residual.abs() < 4.0 * f64::EPSILON * C_P,
        "residual {residual:e}"
    );
}

/// The incident's mechanism: a cost that cancels in decimal is zero, so the presolved solve is
/// `Optimal` at 0, as the presolve-off solve is, and not `Unbounded`.
#[test]
fn a_cost_that_cancels_in_decimal_is_not_an_unbounded_ray() {
    let lp = model(C_D);
    let (status, objective) = solved(&lp, PresolveMode::Off);
    assert_eq!(status, Status::Optimal);
    assert!(objective.abs() < 1e-6, "{objective}");
    let (status, objective) = solved(&lp, PresolveMode::On);
    assert_eq!(status, Status::Optimal, "presolved: {objective}");
    assert!(objective.abs() < 1e-6, "{objective}");
}

/// The other side: a cost that does not cancel (off by `1e-3`, far outside its error bound) keeps
/// its sign, and the model is unbounded with presolve on as with it off.
#[test]
fn a_genuine_small_cost_keeps_its_sign() {
    let lp = model(C_D + 1e-3);
    assert_eq!(solved(&lp, PresolveMode::Off).0, Status::Unbounded);
    assert_eq!(solved(&lp, PresolveMode::On).0, Status::Unbounded);
}
