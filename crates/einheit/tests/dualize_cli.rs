//! `lp.simplex.dualize = "on" | "off"` on the CLI: the arm is echoed on `stats.dualized`, the optimum is
//! the direct solve's, and a malformed value is refused.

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
        .arg("lp.simplex.presolve.mode=on");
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

fn objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Objective value: "))
        .unwrap_or_else(|| panic!("objective line missing from stdout:\n{stdout}"))
        .trim()
        .parse()
        .expect("objective parses")
}

fn stat(stdout: &str, key: &str) -> String {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .unwrap_or_else(|| panic!("{key} missing from stdout:\n{stdout}"))
        .to_string()
}

#[test]
fn the_dualize_arm_reaches_the_direct_optimum_and_is_echoed() {
    for fixture in ["afiro.mps", "25fv47.mps"] {
        let (off, _, ok_off) = run_lp(fixture, &["--set", "lp.simplex.dualize=off"]);
        let (on, err, ok_on) = run_lp(fixture, &["--set", "lp.simplex.dualize=on"]);
        assert!(ok_off && ok_on, "{fixture}: a solve failed:\n{err}");
        assert!(off.contains("Model status: Optimal") && on.contains("Model status: Optimal"));
        assert_eq!(stat(&off, "stats.dualized"), "0");
        assert_eq!(stat(&on, "stats.dualized"), "1");
        let (a, b) = (objective(&off), objective(&on));
        assert!(
            (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
            "{fixture}: optimum moved through the dual: {a} vs {b}"
        );
    }
}

#[test]
fn the_default_is_off() {
    let (out, _, ok) = run_lp("afiro.mps", &[]);
    assert!(ok);
    assert_eq!(stat(&out, "stats.dualized"), "0");
}

#[test]
fn a_malformed_value_is_refused() {
    let (_, err, ok) = run_lp("afiro.mps", &["--set", "lp.simplex.dualize=maybe"]);
    assert!(!ok);
    assert!(
        err.contains("--set lp.simplex.dualize=maybe") && err.contains("wants one of: on, off"),
        "the rejection must name the setting; stderr:\n{err}"
    );
}
