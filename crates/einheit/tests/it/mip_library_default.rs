//! **The library's default MIP search is the command's**: `einheit::mip::solve` on
//! `mip::Options::default()` and `einheit mip` with no search flags branch with the same rule and
//! the same components, so at one racer they walk the same tree. One racer, so the node count is
//! the same on every run of either.

#![cfg(feature = "mip")]

use std::path::PathBuf;
use std::process::Command;

use einheit::ModelBuilder;
use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mps::{parse_mps, write_mps};

/// A 40-item, 4-row 0/1 multi-knapsack with pseudo-random weights: the default search's root
/// cuts and propagation leave it a tree to branch on.
fn multi_knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let mut seed: u64 = 0x2898;
    let mut next = |lo: u64, span: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (lo + (seed >> 33) % span) as f64
    };
    let n = 40;
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), next(10, 90), 0.0, 1.0))
        .collect();
    for i in 0..4 {
        let row: Vec<_> = vars.iter().map(|&v| (v, next(5, 60))).collect();
        let cap = 0.4 * row.iter().map(|&(_, w)| w).sum::<f64>();
        b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// The model as an MPS file under a directory of this test process's own.
fn fixture(lp: &Model) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("einheit-mip-library-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("multi-knapsack.mps");
    std::fs::write(&path, write_mps(lp)).unwrap();
    path
}

/// `key=value` off the MIP contract.
#[track_caller]
fn value<'a>(stdout: &'a str, key: &str) -> &'a str {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
        .unwrap_or_else(|| panic!("no `{key}=` line:\n{stdout}"))
}

#[test]
fn the_library_default_walks_the_commands_tree() {
    let path = fixture(&multi_knapsack());
    // Both sides read the same file, so they search the same model.
    let lp = parse_mps(&std::fs::read_to_string(&path).unwrap()).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_einheit"))
        // The dual-simplex root on both sides: a raced root can take either method's basis, and
        // the trees are compared node by node.
        .args([
            "mip",
            path.to_str().unwrap(),
            "--set",
            "mip.workers=1",
            "--set",
            "mip.lp.root.use=dual",
            // The trees are compared node by node: a lone racer's heuristics budget admits node
            // jobs by wall time, which can differ run to run.
            "--set",
            "mip.heuristics.one_racer_budget_share=off",
            "--stats",
        ])
        .output()
        .expect("the binary runs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let sol = einheit::mip::solve(
        &lp,
        &mip::Options {
            // One racer and the dual-simplex root, as the command runs here, so the two trees can
            // be compared node by node.
            workers: Some(1),
            root_lp: mip::RootLp::Dual,
            heuristic_budget_share_one_racer: 0.0,
            ..mip::Options::default()
        },
    );

    assert_eq!(value(&stdout, "status"), "optimal");
    assert_eq!(sol.status, mip::Status::Optimal);
    let objective: f64 = value(&stdout, "objective").parse().unwrap();
    assert_eq!(objective.to_bits(), sol.objective.to_bits(), "objective");
    let stat = |key: &str| -> u64 { value(&stdout, key).parse().unwrap() };
    assert_eq!(stat("stats.nodes"), sol.nodes, "nodes");
    assert_eq!(stat("stats.lp_iters"), sol.lp_iters, "simplex iterations");
    assert_eq!(
        stat("stats.sb_probes"),
        sol.sb_probes,
        "strong-branching LPs"
    );
    // Non-vacuity: the tree is more than its root, and the rule strong-branched in it, which the
    // most-fractional baseline never does.
    assert!(sol.nodes > 1, "the model closed at the root");
    assert!(
        sol.sb_probes > 0,
        "the library default did not strong-branch"
    );
}
