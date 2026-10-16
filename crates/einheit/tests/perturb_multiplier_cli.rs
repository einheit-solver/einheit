//! **flag-pinning — `lp.simplex.method.dual.perturbation.multiplier` is parsed, and its value reaches the perturbation.**
//! A probe knob has the same trap as a scope selector: a swallowed flag does not crash, it runs
//! the carry in both arms and the ABBA reads 1.00×. Pinned on the real binary: a positive value is
//! accepted, a non-positive or non-numeric one is **rejected** (the proof the flag is parsed
//! rather than taken as a positional), the carry solve perturbs at all on this fixture
//! (`stats.perturb_nonbasic_applied > 0`, so the multiplier has something to scale), a hundredfold
//! magnitude changes the pivot path while the optimum stays the same (the value is threaded, and
//! the perturbation is stripped correctly whatever its size).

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

#[test]
fn the_multiplier_is_threaded_and_the_optimum_is_unchanged() {
    let (carry, err, ok) = run_lp("25fv47.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert!(carry.contains("Model status: Optimal"), "stdout:\n{carry}");
    assert!(
        stat(&carry, "perturb_nonbasic_applied") > 0,
        "25fv47's cold start is not near-optimal, so the carry perturbs — the knob has something \
         to scale; stdout:\n{carry}"
    );

    let (big, err, ok) = run_lp(
        "25fv47.mps",
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.multiplier=100",
        ],
    );
    assert!(
        ok,
        "--set lp.simplex.method.dual.perturbation.multiplier=100 must solve; stderr:\n{err}"
    );
    assert!(big.contains("Model status: Optimal"), "stdout:\n{big}");
    let (oc, ob) = (objective(&carry), objective(&big));
    assert!(
        (oc - ob).abs() <= 1e-6 * oc.abs().max(1.0),
        "a perturbation of any size is stripped before the answer: {oc} vs {ob}"
    );
    assert_ne!(
        stat(&carry, "iters"),
        stat(&big, "iters"),
        "a hundredfold perturbation must change the pivot path — the value did not reach the \
         perturbation"
    );

    let (same, _, ok) = run_lp(
        "25fv47.mps",
        &["--set", "lp.simplex.method.dual.perturbation.multiplier=1"],
    );
    assert!(ok);
    assert_eq!(
        stat(&same, "iters"),
        stat(&carry, "iters"),
        "multiplier 1 IS the carry, pivot for pivot"
    );
}

#[test]
fn a_non_positive_or_non_numeric_multiplier_is_rejected() {
    for bad in ["0", "-2", "abc", "inf"] {
        let (_, err, ok) = run_lp(
            "afiro.mps",
            &[
                "--set",
                &format!("lp.simplex.method.dual.perturbation.multiplier={bad}"),
            ],
        );
        assert!(!ok, "multiplier {bad} must be rejected");
        assert!(
            err.contains("lp.simplex.method.dual.perturbation.multiplier")
                && err.contains("wants a positive"),
            "stderr for {bad}:\n{err}"
        );
    }
    let (_, err, ok) = run_lp(
        "afiro.mps",
        &["--set", "lp.simplex.method.dual.perturbation.multiplier="],
    );
    assert!(!ok);
    assert!(err.contains("wants a positive"), "stderr:\n{err}");
}
