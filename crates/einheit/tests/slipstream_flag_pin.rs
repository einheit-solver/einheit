//! **#1545 flag-pinning — the slipstream arm must demonstrably route.** `--slipstream` is the
//! cross-phase-sparsity race's single opt-in, sugar for its member variants (increment 1: the #1163
//! sparse CHUZR). The flag-pinning trap for a configuration selector is double: the selector can be
//! parsed and echo `stats.slipstream=1` while routing NO member (an ABBA then measures
//! carry-vs-carry), or a member's compiled default can flip and silently drag the "off" arm along.
//! So this test pins, on the real binary: the arm echoes its identity, its member counter proves the
//! member ran, argv order lets an explicit member flag win, and `--no-slipstream` restores the
//! compiled carry.

use std::path::PathBuf;
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn run_lp(args: &[&str]) -> (String, String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(fixture_path("afiro.mps")).arg("--stats");
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.success(),
    )
}

fn stat(stdout: &str, key: &str) -> String {
    stat_line(stdout, &format!("stats.{key}"))
}

fn stat_line(stdout: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("{key} missing from stdout:\n{stdout}"))
        .to_owned()
}

/// **The arm routes and says so.** Under `--slipstream-force` the run must echo
/// `stats.slipstream=1` AND the increment-1 member must demonstrably run (`stats.chuzr_set_scans >
/// 0`) — the counter, not the flag echo, is the non-vacuity evidence
/// (prove-a-knob-fires-before-believing-its-ab).
///
/// The *forced* flag is what pins the member set: since increment 6 plain `--slipstream` also
/// consults the size route, and this fixture (afiro, 21 rows post-presolve) sits far below any
/// plausible break-even, so the routed flag would correctly decline to engage. The route's own
/// behaviour is pinned in `slipstream_route_gate`.
#[test]
fn slipstream_routes_its_member_set() {
    let (stdout, stderr, ok) = run_lp(&["--slipstream-force"]);
    assert!(ok, "--slipstream-force must solve; stderr:\n{stderr}");
    assert!(
        stdout.contains("Model status: Optimal"),
        "stdout:\n{stdout}"
    );
    assert_eq!(stat(&stdout, "slipstream"), "1");
    let scans: u64 = stat(&stdout, "chuzr_set_scans").parse().unwrap();
    assert!(
        scans > 0,
        "the slipstream arm must actually run the sparse CHUZR (chuzr_set_scans > 0), got {scans}"
    );
}

/// **Member 2 preserves the pivot path and the answer.** The sparse `x_B` fold must not change the
/// objective bits or the iteration count against the carry — its whole claim is "same values,
/// fewer rows visited". The fold only fires on pivots whose entering FTRAN armed a support, so its
/// counter is asserted consistent (fires ⇒ flag was on), not necessarily positive on this small
/// fixture — the ladder A/B carries the positive-fire evidence on real instances.
#[test]
fn xfold_sparse_preserves_the_answer() {
    let (carry, _, ok_a) = run_lp(&["--fingerprint"]);
    assert!(ok_a);
    let (arm, _, ok_b) = run_lp(&["--fingerprint", "--xfold-sparse"]);
    assert!(ok_b);
    assert_eq!(
        stat_line(&carry, "fp.obj_bits"),
        stat_line(&arm, "fp.obj_bits"),
        "the sparse fold changed the objective bits"
    );
    assert_eq!(
        stat(&carry, "iters"),
        stat(&arm, "iters"),
        "the sparse fold changed the pivot path"
    );
    assert_eq!(
        stat(&carry, "xfold_sparse_folds"),
        "0",
        "the carry must never take the sparse fold"
    );
}

/// **The carry is untouched.** Without the flag: `stats.slipstream=0` and the member counter reads 0
/// (chuzr-set is default-off today). If a member's default ever flips, this pin forces the
/// `--no-slipstream` semantics to be revisited rather than silently drifting
/// (default-flip-drift-trap-16 discipline).
#[test]
fn carry_runs_without_the_arm() {
    let (stdout, stderr, ok) = run_lp(&[]);
    assert!(ok, "carry must solve; stderr:\n{stderr}");
    assert_eq!(stat(&stdout, "slipstream"), "0");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");
}

/// **Argv order: an explicit member flag wins over the selector.** `--slipstream --no-chuzr-set`
/// keeps the arm identity but removes the member; the inverse order re-enables it. This is the
/// documented sugar-at-position semantics.
#[test]
fn explicit_member_flag_wins_by_position() {
    let (stdout, _, ok) = run_lp(&["--slipstream", "--no-chuzr-set"]);
    assert!(ok);
    assert_eq!(stat(&stdout, "slipstream"), "1");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");

    let (stdout, _, ok) = run_lp(&["--no-chuzr-set", "--slipstream"]);
    assert!(ok);
    let scans: u64 = stat(&stdout, "chuzr_set_scans").parse().unwrap();
    assert!(scans > 0, "later --slipstream must re-enable the member");
}

/// **`--no-slipstream` restores the compiled defaults.** `--slipstream --no-slipstream` must be
/// byte-identical in configuration to no flags at all.
#[test]
fn no_slipstream_restores_the_carry() {
    let (stdout, _, ok) = run_lp(&["--slipstream", "--no-slipstream"]);
    assert!(ok);
    assert_eq!(stat(&stdout, "slipstream"), "0");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");
}
