//! **flag-pinning — the slipstream arm must demonstrably route.** Since ADR 0043 (the routed slipstream configuration is the default) the
//! slipstream configuration is the **shipped default**: a no-flag solve arms the size route, which
//! decides per model whether the members (increment 1's sparse CHUZR and increment 2's sparse
//! `x_B` fold) engage. The flag-pinning trap for a configuration selector is double: the selector
//! can be parsed and echo `stats.slipstream=1` while routing NO member (an ABBA then measures
//! carry-vs-carry), or a member's compiled default can flip and silently drag the off-switch along.
//! So this test pins, on the real binary: the default solve is armed and reports the route's
//! decision, `--slipstream-force` engages the members outright, argv order lets an explicit member
//! flag win, and `--no-slipstream` reaches the pre-flip carry.
//!
//! The post-flip discipline (`default-flip-drift-trap-16`) is what
//! [`the_off_switch_reaches_the_pre_flip_carry`] exists for: once a default ships ON, the off-switch
//! is the ONLY route back to the A arm, so it is pinned to be a real carry solve — arm off, both
//! member counters at zero — rather than merely a different spelling of the default.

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
///
/// The A arm is `--no-slipstream`: post-flip a no-flag run is the routed configuration, and while
/// afiro routes out (so the two would agree here), naming the off-switch is what keeps this a
/// carry-vs-member comparison on any fixture rather than on this one.
#[test]
fn xfold_sparse_preserves_the_answer() {
    let (carry, _, ok_a) = run_lp(&["--fingerprint", "--no-slipstream"]);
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

/// **The default solve is route-armed and reports what the route decided (ADR 0043 (the routed slipstream configuration is the default)).** Without any
/// flag the arm is armed, so `stats.slipstream` is the routed decision — never `0`, which post-flip
/// means "the off-switch was given". afiro is 21 rows post-presolve, far below any plausible
/// break-even, so the decision must be `2` (armed, routed to the carry) and both member counters
/// must read 0: a routed-out solve runs the carry's code, not something near it.
///
/// This replaces the pre-flip `carry_runs_without_the_arm`, which pinned the opposite contract
/// (no flag ⇒ `slipstream=0`). That pin was the promotion's tripwire and it fired as designed.
#[test]
fn the_default_solve_is_route_armed() {
    let (stdout, stderr, ok) = run_lp(&[]);
    assert!(
        ok,
        "the default configuration must solve; stderr:\n{stderr}"
    );
    assert_eq!(
        stat(&stdout, "slipstream"),
        "2",
        "afiro must be routed OUT by the default configuration — `0` would mean the route is not \
         armed at all, i.e. the flip was reverted"
    );
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");
    assert_eq!(stat(&stdout, "xfold_sparse_folds"), "0");
}

/// **The off-switch reaches the pre-flip carry.** Once a default ships ON the off-switch is the only
/// route back to the A arm (`default-flip-drift-trap-16`), so it is pinned to be a real carry solve
/// — arm off, BOTH member counters zero — rather than another spelling of the default. Cross-binary
/// byte-identity against the pre-flip build is a separate check (the promotion's sanity A/B);
/// what belongs here is that the switch reaches a distinct, member-free configuration at all.
#[test]
fn the_off_switch_reaches_the_pre_flip_carry() {
    let (stdout, stderr, ok) = run_lp(&["--no-slipstream"]);
    assert!(ok, "the off-switch must solve; stderr:\n{stderr}");
    assert_eq!(stat(&stdout, "slipstream"), "0");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");
    assert_eq!(stat(&stdout, "xfold_sparse_folds"), "0");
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

/// **The off-switch wins at argv position, and `--slipstream` re-arms after it.** Post-flip these
/// are the two orderings that matter: `--slipstream --no-slipstream` must land on the carry (the
/// later flag wins, so a script that appends the off-switch gets it), and `--no-slipstream
/// --slipstream` must land back on the shipped routed configuration — which on afiro is the
/// routed-out `2`, not `0`.
#[test]
fn the_last_slipstream_flag_on_the_argv_wins() {
    let (stdout, _, ok) = run_lp(&["--slipstream", "--no-slipstream"]);
    assert!(ok);
    assert_eq!(stat(&stdout, "slipstream"), "0");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");

    let (stdout, _, ok) = run_lp(&["--no-slipstream", "--slipstream"]);
    assert!(ok);
    assert_eq!(
        stat(&stdout, "slipstream"),
        "2",
        "a later --slipstream must re-arm the route, not leave the arm off"
    );
}
