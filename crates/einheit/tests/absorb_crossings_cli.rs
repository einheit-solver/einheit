//! Per-pass absorption of boxed crossings — the carry since ADR 0080: on by default, greenbea's
//! dual (whose passes cross on boxed columns) shifts some at the pass; under
//! `--no-dual-absorb-crossings` none is ever shifted; the optimum is the same either way.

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
        .arg("--presolve")
        .arg("off");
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

#[test]
fn crossings_are_absorbed_at_the_pass_by_default_and_never_under_the_off_switch() {
    let (carry, err, ok) = run_lp("greenbea.mps", &["--no-dual-absorb-crossings"]);
    assert!(ok, "the off arm must solve; stderr:\n{err}");
    assert!(carry.contains("Model status: Optimal"), "stdout:\n{carry}");
    assert_eq!(
        stat(&carry, "absorbed_crossings"),
        0,
        "off: nothing is absorbed at the pass"
    );

    let (arm, err, ok) = run_lp("greenbea.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert!(arm.contains("Model status: Optimal"), "stdout:\n{arm}");
    assert!(
        stat(&arm, "absorbed_crossings") > 0,
        "greenbea's passes cross on boxed columns; a zero means the default never reached the \
         update; stdout:\n{arm}"
    );
    assert!(
        (objective(&arm) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
        "same optimum: {} vs {}",
        objective(&arm),
        objective(&carry)
    );
}

#[test]
fn an_unknown_spelling_is_rejected() {
    let (_out, err, ok) = run_lp("afiro.mps", &["--no-dual-absorb-crossing"]);
    assert!(!ok);
    assert!(
        err.contains("unknown") || err.contains("usage"),
        "stderr:\n{err}"
    );
}
