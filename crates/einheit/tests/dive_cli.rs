//! **`--dive` — the warm-start dive replay.** The workload a branch-and-bound search poses to its LP
//! engine is not a root relaxation but a chain of child nodes, each re-solved from its parent's
//! basis. This is the CLI surface that replays such a chain, so a benchmark can time the warm
//! re-solves of two binaries the same way it times their cold solves.
//!
//! What the test pins, and why each arm is there:
//!
//!   * the replay **re-solves every node under its cumulative bounds** — node 2 keeps node 1's
//!     bound, so its optimum is the one the full bound set implies, not the one a fresh node with
//!     only its own increment would reach;
//!   * an **Infeasible child ends the chain** (`dive.stopped_at`) and later nodes are not run;
//!   * the root's own cold report is unchanged and its numbers are **not pooled** into the totals;
//!   * the two preconditions are **refused, not ignored** — presolve on, or a primal driver —
//!     because a swallowed precondition would replay a dive that measures something else;
//!   * a malformed or missing dive file exits non-zero.

use std::path::PathBuf;
use std::process::Command;

/// min −x − y  s.t.  x + y ≤ 1.5,  x + y ≥ 0.2,  x, y ∈ [0, 1].  Root optimum −1.5.
const LP: &str = "\
NAME DIVE
ROWS
 N COST
 L CAP
 G MIN
COLUMNS
 X COST -1.0 CAP 1.0
 X MIN 1.0
 Y COST -1.0 CAP 1.0
 Y MIN 1.0
RHS
 RHS CAP 1.5
 RHS MIN 0.2
BOUNDS
 UP BND X 1.0
 UP BND Y 1.0
ENDATA
";

/// Node 1: x fixed at 0 → −1.  Node 2: + y ≤ 0.5 → −0.5.  Node 3: + y ≤ 0.1 → x + y ≤ 0.1 < 0.2,
/// Infeasible.  Node 4 is never reached.
const DIVE: &str = "\
# a plunge chain, cumulative absolute bounds per line
0 0 0
0 0 0   1 0 0.5
0 0 0   1 0 0.1     # infeasible against the MIN row
0 0 0   1 0 0.05
";

fn write(tag: &str, ext: &str, body: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "einheit-dive-cli-{}-{tag}.{ext}",
        std::process::id()
    ));
    std::fs::write(&p, body).expect("fixture written");
    p
}

fn run(extra: &[&str]) -> (bool, String, String) {
    let lp = write("lp", "mps", LP);
    let out = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .arg("lp")
        .arg(&lp)
        .args(extra)
        .output()
        .expect("einheit runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn value(stdout: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix).map(str::to_owned))
}

#[test]
fn replays_the_chain_under_cumulative_bounds_and_stops_at_the_infeasible_child() {
    let dive = write("chain", "dive", DIVE);
    let (ok, out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        dive.to_str().unwrap(),
    ]);
    assert!(ok, "dive replay failed:\n{out}\n{err}");

    // the root's cold report is untouched
    assert!(out.contains("Model status: Optimal"), "{out}");
    assert!(out.contains("Objective value: -1.5"), "{out}");

    assert_eq!(value(&out, "dive.nodes").as_deref(), Some("4"));
    assert_eq!(
        value(&out, "dive.node.1.status").as_deref(),
        Some("Optimal")
    );
    assert_eq!(
        value(&out, "dive.node.1.objective").as_deref(),
        Some("-1.000000000000")
    );
    // node 2 still carries node 1's x = 0: −0.5, not the −1.5 a fresh "y ≤ 0.5" alone would give
    assert_eq!(
        value(&out, "dive.node.2.status").as_deref(),
        Some("Optimal")
    );
    assert_eq!(
        value(&out, "dive.node.2.objective").as_deref(),
        Some("-0.500000000000")
    );
    assert_eq!(
        value(&out, "dive.node.3.status").as_deref(),
        Some("Infeasible")
    );
    assert!(
        value(&out, "dive.node.3.objective").is_none(),
        "no objective on Infeasible"
    );
    assert!(
        value(&out, "dive.node.4.status").is_none(),
        "node 4 is past the dead end"
    );

    assert_eq!(value(&out, "dive.resolves").as_deref(), Some("3"));
    assert_eq!(value(&out, "dive.stopped_at").as_deref(), Some("3"));
    for key in [
        "dive.resolve_iters",
        "dive.resolve_refactorizes",
        "dive.resolve_wall_secs",
        "dive.node.1.iters",
        "dive.node.1.refactorizes",
        "dive.node.1.wall_secs",
    ] {
        assert!(value(&out, key).is_some(), "missing {key}:\n{out}");
    }
    // the totals sum the re-solves only — the root's wall is reported separately, never pooled
    let per_node: f64 = (1..=3)
        .map(|k| {
            value(&out, &format!("dive.node.{k}.wall_secs"))
                .unwrap()
                .parse::<f64>()
                .unwrap()
        })
        .sum();
    let total: f64 = value(&out, "dive.resolve_wall_secs")
        .unwrap()
        .parse()
        .unwrap();
    assert!((per_node - total).abs() < 1e-5, "{per_node} vs {total}");
}

#[test]
fn a_full_chain_reports_no_stop() {
    let dive = write("full", "dive", "0 0 0\n0 0 0 1 0 0.5\n");
    let (ok, out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        dive.to_str().unwrap(),
    ]);
    assert!(ok, "{out}\n{err}");
    assert_eq!(value(&out, "dive.resolves").as_deref(), Some("2"));
    assert!(value(&out, "dive.stopped_at").is_none(), "{out}");
}

#[test]
fn presolve_on_is_refused() {
    let dive = write("pre", "dive", DIVE);
    let (ok, _out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=on",
        "--dive",
        dive.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(
        err.contains("--dive requires lp.simplex.presolve.mode = off"),
        "{err}"
    );
}

#[test]
fn a_primal_driver_is_refused() {
    let dive = write("primal", "dive", DIVE);
    let (ok, _out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--set",
        "lp.simplex.method.use=primal",
        "--dive",
        dive.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(
        err.contains("--dive requires lp.simplex.method.use = dual"),
        "{err}"
    );
}

#[test]
fn a_malformed_or_missing_dive_file_exits_non_zero() {
    let bad = write("bad", "dive", "0 0\n");
    let (ok, _out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        bad.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(err.contains("expected `col lo hi` triples"), "{err}");

    let oob = write("oob", "dive", "7 0 0\n");
    let (ok, _out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        oob.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(err.contains("out of range"), "{err}");

    let (ok, _out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        "/nonexistent/x.dive",
    ]);
    assert!(!ok);
    assert!(err.contains("--dive /nonexistent/x.dive"), "{err}");
}

#[test]
fn the_persistent_handle_replays_the_chain_without_a_factorize_per_node() {
    // Through the persistent handle every child is warm-started from the basis the handle
    // already holds, so no re-solve factorizes at entry. `lp.simplex.warm_start.handle = false`
    // is the stateless control. Same statuses and
    // objectives on both, and the observable that separates them — the second node's
    // `refactorizes` — reads 0 on the handle against the stateless entry's one.
    let dive = write("chain-handle", "dive", DIVE);
    let path = dive.to_str().unwrap();
    let (ok, plain, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        path,
        "--set",
        "lp.simplex.warm_start.handle=false",
    ]);
    assert!(ok, "stateless replay failed:\n{plain}\n{err}");
    let (ok, warm, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        path,
        "--set",
        "lp.simplex.warm_start.handle=true",
    ]);
    assert!(ok, "handle replay failed:\n{warm}\n{err}");

    assert_eq!(value(&plain, "dive.reopt_handle").as_deref(), Some("0"));
    assert_eq!(value(&warm, "dive.reopt_handle").as_deref(), Some("1"));
    for key in [
        "dive.node.1.status",
        "dive.node.1.objective",
        "dive.node.2.status",
        "dive.node.2.objective",
        "dive.node.3.status",
        "dive.resolves",
        "dive.stopped_at",
    ] {
        assert_eq!(value(&plain, key), value(&warm, key), "{key} differs");
    }
    let count = |out: &str, key: &str| -> u64 { value(out, key).unwrap().parse().unwrap() };
    // Node 1 builds the handle (one factorize, like the stateless entry); node 2 continues on the
    // LU node 1 left — the fast path, and the observable. Node 3 is the infeasible child, whose
    // proof refactorizes inside the solve on either arm; the handle's total still reads below
    // the stateless one factorize-per-re-solve.
    assert_eq!(
        count(&plain, "dive.node.2.refactorizes"),
        1,
        "stateless: every re-solve factorizes"
    );
    assert_eq!(
        count(&warm, "dive.node.2.refactorizes"),
        0,
        "the handle re-solves on its own LU:\n{warm}"
    );
    assert!(
        count(&warm, "dive.resolve_refactorizes") < count(&plain, "dive.resolve_refactorizes"),
        "handle:\n{warm}\nstateless:\n{plain}"
    );
}

#[test]
fn the_child_pricer_option_is_honoured_and_reported_per_node() {
    let dive = write("chain-pricer", "dive", DIVE);
    let path = dive.to_str().unwrap();
    // `inherit` (ADR 0093 (a warm child inherits its parent's steepest-edge weights)): every warm
    // child on its parent's steepest-edge weights.
    let (ok, inherit, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        path,
        "--set",
        "lp.simplex.warm_start.edge_weight=inherit",
    ]);
    assert!(ok, "replay failed:\n{inherit}\n{err}");
    assert_eq!(
        value(&inherit, "dive.node.1.pricer").as_deref(),
        Some("steepest")
    );
    // `devex`: a fresh Devex framework on every child (ADR 0081 (a warm child re-solved on the handle prices on a fresh Devex framework)'s arm).
    let (ok, devex, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        path,
        "--set",
        "lp.simplex.warm_start.edge_weight=devex",
    ]);
    assert!(ok, "devex replay failed:\n{devex}\n{err}");
    assert_eq!(
        value(&devex, "dive.node.1.pricer").as_deref(),
        Some("devex")
    );
    for key in [
        "dive.node.1.objective",
        "dive.node.2.objective",
        "dive.node.3.status",
    ] {
        assert_eq!(value(&inherit, key), value(&devex, key), "{key} differs");
    }
    let (ok, _out, err) = run(&[
        "--set",
        "lp.simplex.presolve.mode=off",
        "--dive",
        path,
        "--set",
        "lp.simplex.warm_start.edge_weight=bogus",
    ]);
    assert!(!ok, "an unknown pricer must be refused; stderr:\n{err}");
}
