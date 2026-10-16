//! **flag-pinning — `lp.simplex.method.dual.perturbation.scope` is parsed, and the published scope demonstrably
//! fires.** The trap for a scope selector is the usual one: a renamed or swallowed flag does not
//! crash, it silently runs the carry in both arms and the ABBA reads a beautiful 1.00×. So this
//! test pins, on the real binary: both values are accepted, an invalid value is **rejected** (the
//! proof the flag is parsed rather than taken as a positional), `nonbasic` perturbs no basic cost
//! (`stats.perturb_basic_applied=0`), and `all` moves the guard-only counter on a fixture whose
//! perturbation is applied (25fv47 — the near-optimal gate skips the perturbation on a basis
//! with fewer than 1000 primal infeasibilities all below 1e-3, which afiro's is).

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

/// **`all` fires.** Same optimum as the no-flag solve, and the guard-only counter positive.
#[test]
fn published_scope_fires_and_keeps_the_optimum() {
    let (carry, err, ok) = run_lp("25fv47.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert!(carry.contains("Model status: Optimal"), "stdout:\n{carry}");

    let (all, err, ok) = run_lp(
        "25fv47.mps",
        &["--set", "lp.simplex.method.dual.perturbation.scope=all"],
    );
    assert!(
        ok,
        "--set lp.simplex.method.dual.perturbation.scope=all must solve; stderr:\n{err}"
    );
    assert!(all.contains("Model status: Optimal"), "stdout:\n{all}");
    assert!(
        stat(&all, "perturb_basic_applied") > 0,
        "the published scope must perturb basic costs on 25fv47 (the fixture must be one the \
         perturbation is applied on, or the assertion above is itself vacuous):\n{all}"
    );
    let (a, b) = (objective(&carry), objective(&all));
    assert!(
        (a - b).abs() <= 1e-6 * a.abs().max(1.0),
        "same optimum under both scopes: carry {a} vs all {b}"
    );
}

/// **`nonbasic` is accepted and perturbs no basic cost.**
#[test]
fn nonbasic_is_accepted_and_perturbs_no_basic_cost() {
    let (out, err, ok) = run_lp(
        "25fv47.mps",
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.scope=nonbasic",
        ],
    );
    assert!(
        ok,
        "--set lp.simplex.method.dual.perturbation.scope=nonbasic must solve; stderr:\n{err}"
    );
    assert_eq!(stat(&out, "perturb_basic_applied"), 0);
}

/// **An invalid value is rejected** — what proves the flag is parsed, not swallowed.
#[test]
fn an_invalid_scope_is_rejected() {
    let (_, err, ok) = run_lp(
        "afiro.mps",
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.scope=published",
        ],
    );
    assert!(!ok, "an unknown scope must fail the run");
    assert!(
        err.contains("--set lp.simplex.method.dual.perturbation.scope=published")
            && err.contains("wants one of: nonbasic, all"),
        "the rejection must name the setting; stderr:\n{err}"
    );
    let (_, err, ok) = run_lp(
        "afiro.mps",
        &["--set", "lp.simplex.method.dual.perturbation.scope="],
    );
    assert!(!ok, "a missing value must fail the run; stderr:\n{err}");
}
