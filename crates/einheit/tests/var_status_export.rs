//! **surface 3 gate — the complete basis status export.**
//!
//! `Solution::var_status` is the warm-start state a B&B node stores and restores: for every
//! variable (structurals then logicals, `ntot = n + m`) whether it is basic or at which bound it
//! sits. `basic_vars` alone loses the nonbasic side — with a *boxed* variable parked at its upper
//! bound, restoring "nonbasic" without the bound is a different (wrong) point. This gate pins:
//!
//! 1. shape: `var_status.len() == n + m`, exactly `m` `Basic` entries;
//! 2. consistency: `var_status[basic_vars[i]] == Basic` for every row `i`;
//! 3. the boxed case: a variable optimal at its **upper** bound reads `NonbasicUpper` (and one at its
//!    lower bound reads `NonbasicLower`) — under both drivers;
//! 4. the reconstructed point: nonbasic statuses + bounds reproduce the reported `x` exactly for
//!    nonbasic structurals.

use einheit::lp::simplex::PresolveMode;
use einheit::lp::{BasisStatus, Driver, Options, Status, solve};
use einheit::model::LpBuilder;

const INF: f64 = f64::INFINITY;

/// min −x₁ + x₂  s.t.  x₁ + x₂ ≤ 4,  x₁ ∈ [0, 3], x₂ ∈ [0, 5].
/// Optimum x₁ = 3 (nonbasic **NonbasicUpper**), x₂ = 0 (nonbasic **NonbasicLower**), slack basic (= 1).
fn boxed_lp() -> einheit::lp::Lp {
    let mut b = LpBuilder::new().named("VAR_STATUS_BOXED");
    let x1 = b.add_var("x1", -1.0, 0.0, 3.0);
    let x2 = b.add_var("x2", 1.0, 0.0, 5.0);
    b.add_constraint("r", &[(x1, 1.0), (x2, 1.0)], f64::NEG_INFINITY, 4.0);
    b.build().expect("boxed model is valid")
}

fn check_boxed(driver: Driver) {
    let lp = boxed_lp();
    // The export under test is the simplex's, so the model is solved as written: presolve's
    // dominated-column rule — ADR 0071 (the dominated-column rule is the shipped presolve default) — fixes this fixture's columns outright, and `var_status`
    // is the reduced model's statement under presolve.
    let opts = Options {
        driver,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&lp, &opts);
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective - (-3.0)).abs() < 1e-9);

    let (n, m) = (lp.num_cols(), lp.num_rows());
    // 1. Shape: one status per structural + logical; exactly m basic.
    assert_eq!(sol.var_status.len(), n + m);
    let basic_count = sol
        .var_status
        .iter()
        .filter(|s| **s == BasisStatus::Basic)
        .count();
    assert_eq!(basic_count, m);

    // 2. Consistency with the row-indexed basis map.
    assert_eq!(sol.basic_vars.len(), m);
    for &k in &sol.basic_vars {
        assert_eq!(sol.var_status[k], BasisStatus::Basic, "basic_vars[{k}]");
    }

    // 3. The boxed case both directions: x₁ at its upper bound, x₂ at its lower.
    assert_eq!(sol.var_status[0], BasisStatus::NonbasicUpper, "x1");
    assert_eq!(sol.var_status[1], BasisStatus::NonbasicLower, "x2");

    // 4. Nonbasic structural statuses reproduce the reported point exactly.
    for (j, s) in sol.var_status[..n].iter().enumerate() {
        let expect = match s {
            BasisStatus::NonbasicLower => lp.col_lower[j],
            BasisStatus::NonbasicUpper => lp.col_upper[j],
            BasisStatus::NonbasicFree => 0.0,
            BasisStatus::Basic => continue,
        };
        assert_eq!(sol.x[j], expect, "nonbasic x[{j}] sits on its bound");
    }
}

#[test]
fn boxed_statuses_export_under_dual_driver() {
    check_boxed(Driver::Dual);
}

#[test]
fn boxed_statuses_export_under_primal_driver() {
    check_boxed(Driver::Primal);
}

/// A free variable (both bounds infinite) that stays nonbasic reads `Free`: cost 0 and no
/// constraint pressure — the solve never moves it off its parked value 0.
#[test]
fn free_variable_reads_free() {
    let mut b = LpBuilder::new().named("VAR_STATUS_FREE");
    let x = b.add_var("x", 1.0, 0.0, 2.0);
    let _y = b.add_var("y", 0.0, f64::NEG_INFINITY, INF);
    b.add_constraint("r", &[(x, 1.0)], 1.0, INF);
    let lp = b.build().expect("free model is valid");
    // The export under test is the simplex's, so the model is solved as written: presolve's
    // empty-column rule (ADR 0070 (the implied-free admission is judged per side, and the empty-column rule ships with it)) — a column with no live row is fixed at the box point its cost
    // favours — would fix the unconstrained `y` at 0 and remove it, and `var_status` is the
    // reduced model's statement under presolve.
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&lp, &opts);
    assert_eq!(sol.status, Status::Optimal);
    // y never enters: it reads Free and sits at 0.
    assert_eq!(sol.var_status[1], BasisStatus::NonbasicFree);
    assert_eq!(sol.x[1], 0.0);
}
