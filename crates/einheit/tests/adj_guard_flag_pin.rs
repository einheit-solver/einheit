//! **#1215 flag-pinning — the consumption-aware guard must not be silently inert.** The relaxed patch
//! guard (`--adj-guard-consumption`) is tuned for the #1136 Commit B column-driven delete
//! (`--ft-update-column-u`), the every-update consumer; it is a no-op without it. A *silently* inert
//! flag is the exact flag-pinning trap: a future ABBA passes the guard alone and measures
//! carry-vs-carry ≈ 1.00×. So the CLI **rejects** the orphan form loudly (non-zero exit), and this
//! test pins that on the real binary — plus that the valid paired form is accepted.

use std::path::PathBuf;
use std::process::Command;

/// Path to an LP fixture the subprocess can open (the rejection fires before the model even loads,
/// but a resolvable instance keeps the test honest about *why* it exited).
fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn run_lp(args: &[&str]) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(fixture_path("afiro.mps"));
    for a in args {
        cmd.arg(a);
    }
    cmd.output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

/// **The orphan form is rejected.** `--adj-guard-consumption` without `--ft-update-column-u` must exit
/// non-zero with a message naming the missing flag — never a silent success that a future ABBA could
/// mistake for a carry-vs-carry wash.
#[test]
fn orphan_adj_guard_consumption_is_rejected() {
    let out = run_lp(&["--adj-guard-consumption"]);
    assert!(
        !out.status.success(),
        "--adj-guard-consumption alone must exit non-zero (it is inert without --ft-update-column-u)"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--ft-update-column-u"),
        "the rejection must name the required flag; got stderr:\n{stderr}"
    );
}

/// **The valid paired form is accepted.** Both flags together is the race configuration — it must
/// solve, not trip the orphan guard.
#[test]
fn paired_flags_are_accepted() {
    let out = run_lp(&["--ft-update-column-u", "--adj-guard-consumption"]);
    assert!(
        out.status.success(),
        "the paired --ft-update-column-u --adj-guard-consumption must solve; stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Model status: Optimal"),
        "paired config should reach Optimal on afiro; stdout:\n{stdout}"
    );
}
