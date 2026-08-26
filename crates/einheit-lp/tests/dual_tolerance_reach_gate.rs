//! **A tolerance-level reduced cost on a wide-reach column is not an optimum (#1677).**
//!
//! The dual feasibility tolerance is an objective *rate* per unit of `x_j`; a column whose
//! coefficients are small moves its rows little per unit, so its feasible reach is large and a
//! reduced cost inside the tolerance on it buys a large objective error. pilot87's default vertex
//! sat 4.8e-4 (1.6e-6 relative) above the optimum the field reports on two columns with
//! `|a| ~ 0.1`, `|d̄| ~ 1e-8` and reach 6e3 — past the Circuit's 1e-6 bar on a cell that had just
//! started converging (#1704). HiGHS lands on the optimum because it prices in scaled space,
//! where the same 1e-7 on `d̄_j·c_j` is `1e-7/c_j` in original units for a column with geometric
//! mean magnitude `1/c_j`, and its unscaled refinement caps the other direction at 1e-7.
//!
//! The fix ([`SimplexCore::dual_tol`]): the FINAL optimality read and the primal cleanup's pricing
//! judge column `j` at `optimality_tol / max(1, 1/√(max|a_ij|·min|a_ij|))` — the scaled-space
//! tolerance where it tightens, never looser than the absolute one; the dual loop's own repairs
//! keep the absolute tolerance. With it the returned point is refined once against the exact
//! columns before the #1715 audit (`refine_basic_values`), and the primal cleanup re-reads its
//! feasibility after every refactorize and at its optimum.
//!
//! * **DTR-1** ([`a_wide_reach_column_is_priced_at_its_scaled_tolerance`]): the mechanism, in-code
//!   — `min −1e-8·x  s.t.  1e-3·x ≤ 1`: the slack basis has `d̄_x = −1e-8`, inside the absolute
//!   1e-7, and the carry returns `Optimal 0`; the optimum is `x = 1000`, objective `−1e-5`.
//! * **DTR-2** ([`pilot87_reaches_the_reference`], slow, `#[ignore]`): pilot87 presolve ON and OFF
//!   within 1e-6 relative of the reference 301.71034733310745 at the default tolerances.

mod common;

use common::{assert_feasible_and_consistent_rel, find_in_cache};
use einheit_lp::model::{Lp, Sense};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit_lp::solution::Status;

/// `min −c·x  s.t.  a·x ≤ 1,  x ≥ 0` — one column, one row.
fn reach_lp(c: f64, a: f64) -> Lp {
    Lp {
        name: "reach".into(),
        sense: Sense::Minimize,
        obj: vec![-c],
        obj_offset: 0.0,
        col_ptr: vec![0, 1],
        row_idx: vec![0],
        val: vec![a],
        col_lower: vec![0.0],
        col_upper: vec![f64::INFINITY],
        row_lower: vec![f64::NEG_INFINITY],
        row_upper: vec![1.0],
        col_type: Vec::new(),
        col_names: vec!["x".into()],
        row_names: vec!["r".into()],
    }
}

/// **DTR-1.** The column's reach is `1/a = 1000`; its reduced cost at the slack basis is `−1e-8`,
/// inside the absolute tolerance. The optimum is `x = 1000`, objective `−1e-5` — the carry stopped
/// at `0`. Both drivers, presolve off (the reduction would otherwise solve it by hand).
#[test]
fn a_wide_reach_column_is_priced_at_its_scaled_tolerance() {
    let lp = reach_lp(1e-8, 1e-3);
    for driver in [Driver::Dual, Driver::Primal] {
        let sol = solve(
            &lp,
            &Options {
                driver,
                presolve: PresolveMode::Off,
                ..Options::default()
            },
        );
        assert_eq!(
            sol.status,
            Status::Optimal,
            "{driver:?}: must solve Optimal"
        );
        assert!(
            (sol.objective - (-1e-5)).abs() <= 1e-12,
            "{driver:?}: objective {} — a reduced cost of −1e-8 on a reach-1000 column is an \
             objective error of 1e-5, not an optimum (the carry returned 0)",
            sol.objective
        );
        assert!(
            (sol.x[0] - 1000.0).abs() <= 1e-6,
            "{driver:?}: x = {}",
            sol.x[0]
        );
        assert_feasible_and_consistent_rel(&lp, &sol);
    }
    // The same column with an ordinary coefficient (reach 1) keeps the absolute tolerance: the
    // 1e-8 is inside it and the slack basis IS the accepted optimum (objective error 1e-8).
    let sol = solve(
        &reach_lp(1e-8, 1.0),
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        sol.objective.abs() <= 1e-8 + 1e-15,
        "reach-1 column: tolerance-level reduced cost stays accepted (objective {})",
        sol.objective
    );
}

/// **DTR-2.** pilot87 at the default tolerances, both presolve arms, within the Circuit's bar of
/// the reference optimum. `cargo nextest run --run-ignored all -E 'test(pilot87_reaches_the_reference)'`.
#[test]
#[ignore = "slow cache-resident Netlib LP (pilot87), both presolve arms; nightly --run-ignored all"]
fn pilot87_reaches_the_reference() {
    const REFERENCE: f64 = 301.710_347_333_107_45;
    let Some(path) = find_in_cache("netlib", "pilot87.mps") else {
        panic!(
            "pilot87.mps not found in the test instance cache — run `cargo run -p einheit-lp \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read pilot87")).expect("parse");
    for presolve in [PresolveMode::On, PresolveMode::Off] {
        let sol = solve(
            &lp,
            &Options {
                presolve,
                max_iters: 300_000,
                ..Options::default()
            },
        );
        assert_eq!(
            sol.status,
            Status::Optimal,
            "pilot87 {presolve:?} must converge (#1704)"
        );
        let rel = (sol.objective - REFERENCE).abs() / REFERENCE;
        assert!(
            rel <= 1e-6,
            "pilot87 {presolve:?}: objective {} is {rel:.2e} relative from the reference {REFERENCE} \
             (the Circuit's bar is 1e-6; the carry read 1.6e-6)",
            sol.objective
        );
    }
}
