//! **flag-pinning — the slipstream arm must demonstrably route.** Since ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried) the
//! slipstream configuration is the **shipped default**: a no-flag solve arms the size route, which
//! decides per model whether the members (increment 1's sparse CHUZR and increment 2's sparse
//! `x_B` fold) engage. The flag-pinning trap for a configuration selector is double: the selector
//! can be parsed and echo `stats.slipstream=1` while routing NO member (an ABBA then measures
//! carry-vs-carry), or a member's compiled default can flip and silently drag the off-switch along.
//! So this test pins, on the real binary: the default solve is armed and reports the route's
//! decision, `lp.simplex.method.dual.slipstream.force` engages the members outright, argv order lets an explicit member
//! flag win, and `lp.simplex.method.dual.slipstream.enabled = false` reaches the pre-flip carry.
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
    run_lp_on("afiro.mps", args)
}

/// The same runner on a named fixture. afiro is 21 rows post-presolve and solves in **3
/// iterations**, which is too small for the entering-column FTRAN to arm a support — so the sparse
/// fold correctly never fires there and cannot witness its own arrival. A pin on the fold's
/// presence needs a fixture big enough to arm one.
fn run_lp_on(fixture: &str, args: &[&str]) -> (String, String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(fixture_path(fixture)).arg("--stats");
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

/// **The arm routes and says so.** Under `lp.simplex.method.dual.slipstream.force` the run must echo
/// `stats.slipstream=1` AND the increment-1 member must demonstrably run (`stats.chuzr_set_scans >
/// 0`) — the counter, not the flag echo, is the non-vacuity evidence
/// (prove-a-knob-fires-before-believing-its-ab).
///
/// The *forced* flag is what pins the member set: since increment 6 plain `lp.simplex.method.dual.slipstream.enabled` also
/// consults the size route, and this fixture (afiro, 21 rows post-presolve) sits far below any
/// plausible break-even, so the routed flag would correctly decline to engage. The route's own
/// behaviour is pinned in `slipstream_route_gate`.
#[test]
fn slipstream_routes_its_member_set() {
    let (stdout, stderr, ok) = run_lp(&["--set", "lp.simplex.method.dual.slipstream.force=true"]);
    assert!(
        ok,
        "--set lp.simplex.method.dual.slipstream.force=true must solve; stderr:\n{stderr}"
    );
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
/// The A arm is `lp.simplex.method.dual.slipstream.enabled = false`: post-flip a no-flag run is the routed configuration, and while
/// afiro routes out (so the two would agree here), naming the off-switch is what keeps this a
/// carry-vs-member comparison on any fixture rather than on this one.
#[test]
fn xfold_sparse_preserves_the_answer() {
    let (carry, _, ok_a) = run_lp(&[
        "--fingerprint",
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=false",
    ]);
    assert!(ok_a);
    let (arm, _, ok_b) = run_lp(&[
        "--fingerprint",
        "--set",
        "lp.simplex.method.dual.slipstream.sparse_x_fold=true",
    ]);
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
        "`--set lp.simplex.method.dual.slipstream.enabled=false` is the PRE-FLIP carry and must never take the sparse fold; the carry \
         itself now does, which is pinned in `the_carry_takes_the_sparse_fold`"
    );
}

/// **The default solve is route-DISARMED, and member 1 is not in the carry.** The size route is no
/// longer carried: re-measured on Tempo against the routed carry, removing the route and both
/// members reads 1.0015 vs the run's own null [0.9925, 1.0076], p = 0.637 — it earns nothing. So a
/// no-flag run reports `slipstream = 0` and never engages the sparse CHUZR.
///
/// This replaces the pre-flip `the_default_solve_is_route_armed`, which pinned the opposite
/// contract (no flag ⇒ `slipstream = 2`) as the tripwire for the route's promotion. It fired as
/// designed when the route was un-promoted — exactly as its own predecessor,
/// `carry_runs_without_the_arm`, had fired when the route arrived.
///
/// The fold's arrival is pinned separately in `the_carry_takes_the_sparse_fold`: afiro is too
/// small to arm a support, so it cannot witness that half.
#[test]
fn the_default_solve_is_route_disarmed() {
    let (stdout, stderr, ok) = run_lp(&[]);
    assert!(
        ok,
        "the default configuration must solve; stderr:\n{stderr}"
    );
    assert_eq!(
        stat(&stdout, "slipstream"),
        "0",
        "the size route must NOT be armed in the carry — a routed decision here would mean the \
         disarming was reverted"
    );
    assert_eq!(
        stat(&stdout, "chuzr_set_scans"),
        "0",
        "member 1 (the sparse CHUZR) is not carried; only `--set lp.simplex.method.dual.slipstream.candidate_set=true` or `--set lp.simplex.method.dual.slipstream.enabled=true` engage it"
    );
}

/// **The carry takes the sparse fold, unconditionally.** This is the load-bearing half of the new
/// carry's identity and the drift trap for `Options::xfold_sparse`: promoted on Tempo 0.9722 vs
/// null [0.9932, 1.0062], p = 0.000, at 39/39 same optimum and identical iteration counts.
///
/// 80bau3b is used rather than afiro because the fold only fires on pivots whose entering FTRAN
/// armed a support: afiro solves in 3 iterations and arms none, while 80bau3b folds on 2,893 of its
/// 2,897 pivots. `lp.simplex.method.dual.slipstream.sparse_x_fold = false` is the A arm of any re-race and must fold zero times.
#[test]
fn the_carry_takes_the_sparse_fold() {
    let (carry, stderr, ok) = run_lp_on("80bau3b.mps", &[]);
    assert!(
        ok,
        "the default configuration must solve; stderr:\n{stderr}"
    );
    let folds: u64 = stat(&carry, "xfold_sparse_folds").parse().unwrap_or(0);
    assert!(
        folds > 0,
        "the carry must take the sparse fold — `xfold_sparse_folds = 0` on a fixture that arms \
         supports means the default was reverted, or the fold stopped firing"
    );

    let (off, _, ok_off) = run_lp_on(
        "80bau3b.mps",
        &[
            "--set",
            "lp.simplex.method.dual.slipstream.sparse_x_fold=false",
        ],
    );
    assert!(ok_off, "the off-switch must solve");
    assert_eq!(
        stat(&off, "xfold_sparse_folds"),
        "0",
        "`--set lp.simplex.method.dual.slipstream.sparse_x_fold=false` is the pre-flip carry and must never take the fold"
    );
}

/// **The off-switch reaches the pre-flip carry.** Once a default ships ON the off-switch is the only
/// route back to the A arm (`default-flip-drift-trap-16`), so it is pinned to be a real carry solve
/// — arm off, BOTH member counters zero — rather than another spelling of the default. Cross-binary
/// byte-identity against the pre-flip build is a separate check (the promotion's sanity A/B);
/// what belongs here is that the switch reaches a distinct, member-free configuration at all.
#[test]
fn the_off_switch_reaches_the_pre_flip_carry() {
    let (stdout, stderr, ok) =
        run_lp(&["--set", "lp.simplex.method.dual.slipstream.enabled=false"]);
    assert!(ok, "the off-switch must solve; stderr:\n{stderr}");
    assert_eq!(stat(&stdout, "slipstream"), "0");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");
    assert_eq!(stat(&stdout, "xfold_sparse_folds"), "0");
}

/// **Argv order: an explicit member flag wins over the selector.** `--set lp.simplex.method.dual.slipstream.enabled=true --set lp.simplex.method.dual.slipstream.candidate_set=false`
/// keeps the arm identity but removes the member; the inverse order re-enables it. This is the
/// documented sugar-at-position semantics.
#[test]
fn explicit_member_flag_wins_by_position() {
    let (stdout, _, ok) = run_lp(&[
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=true",
        "--set",
        "lp.simplex.method.dual.slipstream.candidate_set=false",
    ]);
    assert!(ok);
    assert_eq!(stat(&stdout, "slipstream"), "1");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");

    let (stdout, _, ok) = run_lp(&[
        "--set",
        "lp.simplex.method.dual.slipstream.candidate_set=false",
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=true",
    ]);
    assert!(ok);
    let scans: u64 = stat(&stdout, "chuzr_set_scans").parse().unwrap();
    assert!(
        scans > 0,
        "later --set lp.simplex.method.dual.slipstream.enabled=true must re-enable the member"
    );
}

/// **The off-switch wins at argv position, and `lp.simplex.method.dual.slipstream.enabled` re-arms after it.** Post-flip these
/// are the two orderings that matter: `--set lp.simplex.method.dual.slipstream.enabled=true --set lp.simplex.method.dual.slipstream.enabled=false` must land on the carry (the
/// later setting wins, so a script that appends the off-switch gets it), and `false` then `true`
/// must land back on the shipped routed configuration — which on afiro is the
/// routed-out `2`, not `0`.
#[test]
fn the_last_slipstream_flag_on_the_argv_wins() {
    let (stdout, _, ok) = run_lp(&[
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=true",
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=false",
    ]);
    assert!(ok);
    assert_eq!(stat(&stdout, "slipstream"), "0");
    assert_eq!(stat(&stdout, "chuzr_set_scans"), "0");

    let (stdout, _, ok) = run_lp(&[
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=false",
        "--set",
        "lp.simplex.method.dual.slipstream.enabled=true",
    ]);
    assert!(ok);
    assert_eq!(
        stat(&stdout, "slipstream"),
        "2",
        "a later --set lp.simplex.method.dual.slipstream.enabled=true must re-arm the route, not leave the arm off"
    );
}
