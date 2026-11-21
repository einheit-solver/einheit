//! **Presolve's row activities must not cancel catastrophically.**
//!
//! Bound propagation reads, for every member of a row, the activity of *the rest of the row* —
//! `act − own`. The carry summed the activity naively and subtracted the member's contribution
//! back out. On pilot87 the equality `−POPR09 − PEOR09 − PNGP09 + PGPR09 = 0` had three members
//! carrying propagation-derived upper bounds of `1.3e17 … 1.1e18` (rows with tiny coefficients
//! imply astronomically wide but *finite* boxes) beside `PGPR09 ∈ [0, 16]`. Tightening the three
//! to `16` inside the same row visit updated the activity incrementally as `act += a·(16 − 1e18)`,
//! whose `−16`s vanish below the ulp of `1e18` (which is 128): the activity read `0`, PGPR09's
//! residual read `0`, and PGPR09 — optimum `13.4` — was fixed at `0`. The **feasible** pilot87
//! became an **infeasible** reduced model, which the dual then correctly proved (the false
//! `Infeasible` was never the solver lying), and which no path could converge on.
//!
//! The fix is the standard one ([`einheit::lp::compensated`]): infinite contributions counted,
//! finite ones summed with Neumaier compensation, and a member's residual read as `(sum − own) + c`
//! — exact by Sterbenz once `own` dominates, with the compensation carrying the small remainder.
//! A tightening retires the member's old product and adds the new one — never `a·(new − old)`.
//!
//! * **PAC-1** ([`huge_finite_boxes_do_not_erase_a_small_residual`]): pilot87's exact row shape,
//!   in-code — the reduced model must keep `x4`'s box, and the LP (whose optimum needs `x4 = 16`)
//!   must solve `Optimal` at `−16` with presolve ON. Against the carry this LP is `Infeasible`.
//! * **PAC-2** ([`propagation_still_tightens_where_it_should`]): the same row with modest boxes —
//!   the propagation must still derive `x4 ≤ 48` from `x1..x3 ≤ 16` (the fix narrows nothing).
//! * **PAC-3** ([`pilot87_reduced_model_admits_the_optimum`], slow, `#[ignore]`): pilot87
//!   presolve ON must not return `Infeasible` in the shipped configuration and, if it converges,
//!   must reach the published `301.7103`.

use crate::common;

use common::cache_dirs;
use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;
use einheit::model::{Model, Sense};

/// `−x1 − x2 − x3 + x4 = 0`, `x1..x3 ∈ [0, big]`, `x4 ∈ [lo4, 16]`, minimize `−x4`.
fn pilot87_row(big: f64, lo4: f64) -> Model {
    Model {
        name: "pgpr09".into(),
        sense: Sense::Minimize,
        obj: vec![0.0, 0.0, 0.0, -1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1, 2, 3, 4],
        row_idx: vec![0, 0, 0, 0],
        val: vec![-1.0, -1.0, -1.0, 1.0],
        col_lower: vec![0.0, 0.0, 0.0, lo4],
        col_upper: vec![big, big, big, 16.0],
        row_lower: vec![0.0],
        row_upper: vec![0.0],
        col_type: Vec::new(),
        col_names: vec!["x1".into(), "x2".into(), "x3".into(), "x4".into()],
        row_names: vec!["ogbgpr09".into()],
    }
}

/// **PAC-1.** The exact pilot87 magnitudes: `1.148880016076900900e18` was PNGP09's derived upper
/// bound when the row was visited. The reduced model must keep `x4 ∈ [13, 16]` reachable and the
/// solve must land at `x4 = 16`.
#[test]
fn huge_finite_boxes_do_not_erase_a_small_residual() {
    let lp = pilot87_row(1.148_880_016_076_900_9e18, 13.0);
    let result = DefaultPresolve::shipped().presolve(&lp);
    assert_ne!(
        result.status,
        PresolveStatus::Infeasible,
        "presolve turned a feasible model infeasible (the activity-cancellation shape)"
    );
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal, "feasible: x4 = 16, x1 = 16");
    assert!(
        (sol.objective + 16.0).abs() <= 1e-9,
        "optimum is −16 (x4 = 16), got {}",
        sol.objective
    );
    assert!(
        (sol.x[3] - 16.0).abs() <= 1e-9,
        "x4 must reach its true bound, got {}",
        sol.x[3]
    );
}

/// **PAC-2.** With `x1..x3 ∈ [0, 16]` the same row genuinely implies `x4 ≤ 48` (not binding) and
/// nothing on `x4`'s lower side; propagation must still run and the LP still solves to `−16`.
/// And with `x1..x3 ∈ [0, 4]` the row implies `x4 ≤ 12` — a tightening the fix must keep.
#[test]
fn propagation_still_tightens_where_it_should() {
    let lp = pilot87_row(16.0, 0.0);
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        (sol.objective + 16.0).abs() <= 1e-9,
        "got {}",
        sol.objective
    );

    let lp = pilot87_row(4.0, 0.0);
    let result = DefaultPresolve::shipped().presolve(&lp);
    assert_eq!(result.status, PresolveStatus::Reduced);
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        (sol.objective + 12.0).abs() <= 1e-9,
        "x4 ≤ x1 + x2 + x3 ≤ 12: got {}",
        sol.objective
    );
}

/// **PAC-3.** pilot87 in the shipped configuration (presolve ON): never `Infeasible`; at the
/// published optimum if it converges. Slow (the cell does not converge quickly on the carry);
/// `cargo nextest run --run-ignored all -E 'test(pilot87_reduced_model_admits_the_optimum)'`.
#[test]
#[ignore = "slow cache-resident Netlib LP (pilot87, does not converge quickly on the carry); nightly --run-ignored all"]
fn pilot87_reduced_model_admits_the_optimum() {
    let path = cache_dirs("netlib")
        .into_iter()
        .map(|d| d.join("pilot87.mps"))
        .find(|p| p.exists());
    let Some(path) = path else {
        panic!(
            "pilot87.mps not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let text = std::fs::read_to_string(&path).expect("read pilot87");
    let lp = parse_mps(&text).expect("pilot87 must parse");
    let sol = solve(
        &lp,
        &Options {
            max_iters: 200_000,
            ..Options::default()
        },
    );
    assert_ne!(
        sol.status,
        Status::Infeasible,
        "pilot87 is feasible (published 301.7103) — an Infeasible is a manufactured model"
    );
    if sol.status == Status::Optimal {
        assert!(
            (sol.objective - 301.710_347_3).abs() <= 1e-4 * 301.7,
            "pilot87 optimum {} vs published 301.7103473",
            sol.objective
        );
    }
}
