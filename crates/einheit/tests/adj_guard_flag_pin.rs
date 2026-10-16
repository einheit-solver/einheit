//! **flag-pinning — the consumption-aware guard must not be silently inert.** The relaxed patch
//! guard (`lp.simplex.factorization.adj_guard_consumption`) is tuned for the Commit B column-driven delete
//! (`lp.simplex.factorization.update_column_u`), the every-update consumer; it is a no-op without it. A *silently* inert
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

/// **The orphan form is rejected.** The guard on with the delete off must exit non-zero with a message
/// naming the missing flag — never a silent success a future ABBA could mistake for a carry-vs-carry
/// wash. Post-flip (ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default), both default ON) the orphan is reached by turning the delete off while
/// the guard stays default-on: `lp.simplex.factorization.update_column_u = false` alone. This is exactly the mistake the
/// flag-pinning rule guards against once the default carries both flags.
#[test]
fn orphan_adj_guard_consumption_is_rejected() {
    let out = run_lp(&["--set", "lp.simplex.factorization.update_column_u=false"]);
    assert!(
        !out.status.success(),
        "--set lp.simplex.factorization.update_column_u=false alone (guard still default-on) must exit non-zero — the guard is \
         inert without --set lp.simplex.factorization.update_column_u=true"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("lp.simplex.factorization.update_column_u"),
        "the rejection must name the required flag; got stderr:\n{stderr}"
    );
}

/// **Both valid directions are accepted.** The paired race config (both explicit on) and the old carry
/// (all explicit off) must each solve, not trip the orphan guard — the old A-arm stays reachable
/// post-flip (default-flip-drift-trap-16).
///
/// **The old-carry arm grew a third flag at the ADR 0036 (the maintained column store is labelled by anchor, not by U-position) flip.** `u_anchor` is default-ON and also
/// requires `lp.simplex.factorization.update_column_u`, so `--set lp.simplex.factorization.update_column_u=false --set lp.simplex.factorization.adj_guard_consumption=false` now
/// orphans it and is correctly rejected. The invocation changed, not the expectation: the pre-
/// carry is still reachable, it is just spelled with all three off-switches.
#[test]
fn both_directions_are_accepted() {
    for arm in [
        &[
            "--set",
            "lp.simplex.factorization.update_column_u=true",
            "--set",
            "lp.simplex.factorization.adj_guard_consumption=true",
        ][..],
        &[
            "--set",
            "lp.simplex.factorization.update_column_u=false",
            "--set",
            "lp.simplex.factorization.adj_guard_consumption=false",
            "--set",
            "lp.simplex.factorization.u_anchor=false",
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
