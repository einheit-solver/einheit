//! **flag-pinning — a part of the column-driven update must not be silently inert.** The relaxed
//! patch guard (`…update.column_driven.consumption_guard`) and the anchored store
//! (`…update.column_driven.anchor`) are parts of the column-driven delete
//! (`…update.column_driven.enabled`) and do nothing without it. A part named on with the update off
//! is the flag-pinning trap: an ABBA would measure carry-vs-carry ≈ 1.00×. So the CLI rejects that
//! form loudly, while the update off alone turns its parts off with it.

use std::path::PathBuf;
use std::process::Command;

/// Path to an LP fixture the subprocess can open (the rejection fires before the model even loads,
/// but a resolvable instance keeps the test honest about *why* it exited).
fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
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

/// **A part named on without the update is rejected.** The guard or the anchored store set on with
/// the column-driven update off must exit non-zero with a message naming the update — never a
/// silent success a future ABBA could mistake for a carry-vs-carry wash.
#[test]
fn a_part_named_on_without_the_update_is_rejected() {
    for part in ["consumption_guard", "anchor"] {
        let on = format!("lp.simplex.factorization.update.column_driven.{part}=true");
        let out = run_lp(&[
            "--set",
            "lp.simplex.factorization.update.column_driven.enabled=false",
            "--set",
            &on,
        ]);
        assert!(
            !out.status.success(),
            "{on} beside enabled=false must exit non-zero: the part does nothing without the update"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("lp.simplex.factorization.update.column_driven"),
            "the rejection must name the update; got stderr:\n{stderr}"
        );
    }
}

/// **The update and the old carry are both reachable.** The update on with its guard named, and the
/// update off alone, must each solve. Off alone turns its anchored store and consumption guard off
/// with it (they are parts of the update), so the pre-carry is one setting.
#[test]
fn both_directions_are_accepted() {
    for arm in [
        &[
            "--set",
            "lp.simplex.factorization.update.column_driven.enabled=true",
            "--set",
            "lp.simplex.factorization.update.column_driven.consumption_guard=true",
        ][..],
        &[
            "--set",
            "lp.simplex.factorization.update.column_driven.enabled=false",
        ][..],
    ] {
        let out = run_lp(arm);
        assert!(
            out.status.success(),
            "config {arm:?} must solve; stderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("Model status: Optimal"),
            "config {arm:?} should reach Optimal on afiro; stdout:\n{stdout}"
        );
    }
}
