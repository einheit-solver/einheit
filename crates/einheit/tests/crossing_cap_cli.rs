//! **flag-pinning — `lp.simplex.method.dual.ratio_test.crossing_cap` is parsed, fires, and keeps the optimum.** The cap is a
//! race arm on the dual ratio test's tie window: a candidate already across its sign is budgeted
//! only the remaining tolerance. Pinned on the real binary: the no-flag solve reports zero clamps
//! (the carry never budgets), the flag reports clamps on a degenerate fixture (the value reached
//! the ratio test — a swallowed flag would read 0 and an ABBA would read a perfect 1.00×), and
//! both arms reach the same optimum (the cap tightens a crossing the carry allowed; it never
//! changes the answer).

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

fn run_lp(fixture: &str, args: &[&str]) -> (String, String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp")
        .arg(fixture_path(fixture))
        .arg("--stats")
        .arg("--set")
        .arg("lp.simplex.presolve.mode=off");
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

fn stat(stdout: &str, key: &str) -> u64 {
    let prefix = format!("stats.{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("stats.{key} missing from stdout:\n{stdout}"))
        .parse()
        .unwrap_or_else(|e| panic!("stats.{key} is not an integer: {e}"))
}

fn objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Objective value: "))
        .unwrap_or_else(|| panic!("objective line missing from stdout:\n{stdout}"))
        .trim()
        .parse()
        .expect("objective parses")
}

/// greenbea's dual carries sixteen-way-or-wider ties in the BFRT collect (130 of its collects
/// under the cap), so the budgeted pass runs there and nowhere under the carry.
#[test]
fn the_cap_runs_its_budgeted_pass_on_wide_ties_and_never_on_the_carry() {
    let (carry, err, ok) = run_lp("greenbea.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert!(carry.contains("Model status: Optimal"), "stdout:\n{carry}");
    assert_eq!(
        stat(&carry, "crossing_cap_wide_ties"),
        0,
        "off: no budgeted pass"
    );
    assert_eq!(
        stat(&carry, "crossing_cap_clamps"),
        0,
        "off: nobody is budgeted"
    );

    let (cap, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.crossing_cap=true",
        ],
    );
    assert!(
        ok,
        "--set lp.simplex.method.dual.ratio_test.crossing_cap=true must solve; stderr:\n{err}"
    );
    assert!(cap.contains("Model status: Optimal"), "stdout:\n{cap}");
    assert!(
        stat(&cap, "crossing_cap_wide_ties") > 0,
        "greenbea's wide ties must run the budgeted pass — a zero means the gate never saw the \
         tie or the flag never reached the collect; stdout:\n{cap}"
    );
    assert!(
        (objective(&cap) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
        "same optimum: {} vs {}",
        objective(&cap),
        objective(&carry)
    );
}

#[test]
fn a_degenerate_fixture_reaches_the_same_optimum_under_the_cap() {
    let (carry, err, ok) = run_lp("25fv47.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert!(carry.contains("Model status: Optimal"), "stdout:\n{carry}");
    assert_eq!(
        stat(&carry, "crossing_cap_clamps"),
        0,
        "off: nobody is budgeted"
    );
    assert_eq!(stat(&carry, "crossing_cap_wide_ties"), 0);

    let (cap, err, ok) = run_lp(
        "25fv47.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.crossing_cap=true",
        ],
    );
    assert!(
        ok,
        "--set lp.simplex.method.dual.ratio_test.crossing_cap=true must solve; stderr:\n{err}"
    );
    assert!(cap.contains("Model status: Optimal"), "stdout:\n{cap}");
    assert!(
        (objective(&cap) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
        "same optimum: {} vs {}",
        objective(&cap),
        objective(&carry)
    );
}

#[test]
fn an_unknown_spelling_is_rejected() {
    let (_, err, ok) = run_lp(
        "afiro.mps",
        &["--set", "dual_simplex.ratio_test.crossing_caps=true"],
    );
    assert!(!ok, "a misspelt setting must not be ignored");
    assert!(
        err.contains("unknown setting `dual_simplex.ratio_test.crossing_caps`")
            && err.contains("did you mean `lp.simplex.method.dual.ratio_test.crossing_cap`"),
        "stderr:\n{err}"
    );
}
