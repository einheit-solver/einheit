//! **A node whose warm start fails numerically is solved cold, not given up on.**
//!
//! einheit-lp reports two numerical failures of a warm start as `IterationLimit`: an unrepairable
//! singular basis, and a concluded point the final feasibility audit rejects
//! (`StopReason::SingularBasis` / `StopReason::InfeasiblePoint`). The node is not at fault — the
//! basis it started from is — so [`solve_node`] solves the same node cold before the search would
//! stop on it. Without that retry the whole branch-and-bound search ends `unknown` the first time
//! any racer meets such a node.
//!
//! The fixture is a node of MIPLIB's noswot, captured from a racing search: its root-to-node bound
//! changes and its parent's basis. It is the node on which the retry was found to be needed: warm,
//! einheit-lp once concluded on a point the audit rejected after 23 pivots (a pivot on an `α` of
//! `1.2e-6` had left the maintained basic values `1.5e-4` off on one row, and the dual declared
//! optimality on those values), while cold it is optimal at -42.61595966182386. einheit-lp now
//! judges optimality on the same settled point the audit reads, so the warm start concludes at
//! the cold optimum and [`solve_node`] has nothing to retry; the node stays here as the regression
//! it is — a retry that fires on it again means the LP-side fix has regressed.

#![cfg(feature = "mip")]

use std::path::PathBuf;

use einheit::lp::solution::BasisStatus;
use einheit::lp::{
    Driver, LpReopt, Options, PresolveMode, Status, StopReason, WarmStart, reoptimize,
};
use einheit::mip::{solve_node, solve_node_on};
use einheit::model::mps::parse_mps;

/// The node's bound changes, root first: `(column, lower, upper)`.
const TRAIL: &[(usize, f64, f64)] = &[
    (51, 0.0, 9.0),
    (2, 0.0, 0.0),
    (42, 0.0, 0.0),
    (7, 1.0, 1.0),
    (50, 1.0, 1.0),
    (69, 0.0, 0.0),
    (61, 1.0, 100_000.0),
    (52, 1.0, 1.0),
    (3, 0.0, 0.0),
    (17, 0.0, 0.0),
    (54, 1.0, 1.0),
    (63, 0.0, 3.0),
    (91, 1.0, 100_000.0),
    (30, 1.0, 1.0),
    (1, 0.0, 0.0),
    (32, 0.0, 0.0),
    (15, 0.0, 0.0),
    (33, 1.0, 1.0),
    (18, 1.0, 1.0),
    (20, 0.0, 0.0),
    (28, 0.0, 0.0),
    (21, 0.0, 0.0),
    (60, 1.0, 1.0),
    (40, 1.0, 1.0),
    (29, 1.0, 1.0),
    (14, 0.0, 0.0),
    (9, 0.0, 0.0),
    (8, 0.0, 0.0),
    (78, 0.0, 0.0),
    (23, 1.0, 1.0),
    (76, 0.0, 0.0),
    (11, 0.0, 0.0),
    (45, 1.0, 1.0),
    (12, 0.0, 0.0),
    (25, 0.0, 0.0),
    (26, 0.0, 0.0),
    (65, 1.0, 100_000.0),
    (74, 1.0, 1.0),
    (43, 1.0, 1.0),
    (6, 0.0, 0.0),
    (27, 1.0, 1.0),
];

/// The parent's basis, one digit per variable (structurals, then logicals): 0 basic, 1 at lower,
/// 2 at upper.
const BASIS: &str = "1222112122122122121122010220211121000110112101110010101000001000010002000010202000010001000111012000000001011111000110010100111022202000020002020010100000000001000000000000101000000110002222000000000010101001101010101000010010001010202220002100202101000001000000000100002200202020202000000101022022000000010022";

/// The cold optimum of the node.
const NODE_OPTIMUM: f64 = -42.615_959_661_823_86;

/// `<cache>/node-lp-work/noswot.mps`: the `EINHEIT_TEST_CACHE` override, this checkout's cache,
/// then the main checkout's (a worktree does not carry the gitignored cache).
fn find_noswot() -> Option<PathBuf> {
    const SUB: &str = "node-lp-work/noswot.mps";
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut candidates = Vec::new();
    if let Some(root) = std::env::var_os("EINHEIT_TEST_CACHE") {
        candidates.push(PathBuf::from(root).join(SUB));
    }
    candidates.push(manifest.join("tests/cache").join(SUB));
    if let Ok(out) = std::process::Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(&manifest)
        .output()
        && let Some(main) = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).parent()
    {
        candidates.push(main.join("crates/einheit/tests/cache").join(SUB));
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
fn the_noswot_node_concludes_warm_and_is_not_retried() {
    let Some(path) = find_noswot() else {
        let note = "node-lp-work/noswot.mps not found in the test instance cache — run `cargo run \
                    -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let basis: Vec<BasisStatus> = BASIS
        .bytes()
        .map(|b| match b {
            b'0' => BasisStatus::Basic,
            b'1' => BasisStatus::NonbasicLower,
            _ => BasisStatus::NonbasicUpper,
        })
        .collect();
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());
    let warm = WarmStart {
        basis: &basis,
        bound_changes: TRAIL,
    };
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };

    // The LP-side fix: the warm start concludes on the cold optimum.
    let alone = reoptimize(&lp, &warm, &opts);
    assert_eq!(
        (alone.status, alone.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "the warm start ended {:?} after {} pivots — the LP-side fix has regressed",
        alone.stop_reason,
        alone.iters
    );
    assert!(
        (alone.objective - NODE_OPTIMUM).abs() < 1e-7,
        "warm node objective {} against {NODE_OPTIMUM}",
        alone.objective
    );
    assert!(alone.iters > 0, "the warm start pivoted");

    // So the driver has nothing to retry, and hands the warm solve back as it stands.
    let (sol, retried) = solve_node(&lp, &warm, &opts);
    assert!(!retried, "a concluded warm start is never re-solved cold");
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.iters, alone.iters,
        "the warm solve is returned, not a cold one"
    );
    assert!((sol.objective - NODE_OPTIMUM).abs() < 1e-7);

    // The same node on a persistent handle (the node loop's `node_handle`): concluded warm,
    // not retried.
    let mut handle = LpReopt::new();
    let (on, retried) = solve_node_on(&mut handle, &lp, &warm, &opts);
    assert!(
        !retried,
        "a concluded warm start on the handle is never re-solved cold"
    );
    assert_eq!(on.status, Status::Optimal);
    assert!((on.objective - NODE_OPTIMUM).abs() < 1e-7);
}

#[test]
fn a_budget_stop_is_not_retried() {
    // A cap is the caller's budget: `solve_node` returns it as it stands.
    let mut b = einheit::model::ModelBuilder::new();
    let x = b.add_var("x", -1.0, 0.0, 4.0);
    let y = b.add_var("y", -1.0, 0.0, 4.0);
    b.add_constraint("r", &[(x, 2.0), (y, 3.0)], f64::NEG_INFINITY, 7.5);
    let lp = b.build().unwrap();
    let root = einheit::lp::solve(
        &lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(root.status, Status::Optimal);
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        max_iters: 0,
        ..Options::default()
    };
    let (sol, retried) = solve_node(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &[(0, 0.0, 1.0)],
        },
        &opts,
    );
    assert_eq!(sol.status, Status::IterationLimit);
    assert_eq!(sol.stop_reason, StopReason::IterationCap);
    assert!(!retried);
    // The same on a persistent handle.
    let mut handle = LpReopt::new();
    let (on, retried) = solve_node_on(
        &mut handle,
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &[(0, 0.0, 1.0)],
        },
        &opts,
    );
    assert_eq!(on.status, Status::IterationLimit);
    assert_eq!(on.stop_reason, StopReason::IterationCap);
    assert!(!retried);
}
