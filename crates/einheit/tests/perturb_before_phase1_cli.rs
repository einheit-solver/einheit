//! **flag-pinning — `lp.simplex.method.dual.perturbation.before_phase1` is parsed, and demonstrably fires.** The
//! trap for a race-arm flag is the usual one: a renamed or swallowed flag does not crash, it
//! silently runs the carry in both arms and the ABBA reads a beautiful 1.00×. So this test pins,
//! on the real binary: the no-flag solve is the carry (`stats.perturb_before_phase1_applied=0`,
//! `stats.perturb_bound_flip_applied>0`), the flag moves the guard-only counter and zeroes the
//! handoff one (the perturbation is carried through, not re-drawn), `--no-…` is accepted and
//! reads as the carry, and the objective matches across the three. 25fv47 is the fixture: its
//! cold basis is far from near-optimal, so the perturbation is applied on every arm.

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

fn run_lp(fixture: &str, args: &[&str]) -> (String, bool) {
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
        .unwrap_or_else(|e| panic!("objective is not a number: {e}"))
}

#[test]
fn perturb_before_phase1_flag_is_parsed_and_fires() {
    let (carry, ok) = run_lp("25fv47.mps", &[]);
    assert!(ok, "the no-flag solve must succeed:\n{carry}");
    assert!(carry.contains("Model status: Optimal"), "{carry}");
    assert_eq!(
        stat(&carry, "perturb_before_phase1_applied"),
        0,
        "the compiled default must be OFF (the carry perturbs at the handoff)"
    );
    assert!(
        stat(&carry, "perturb_bound_flip_applied") > 0,
        "the carry must perturb 25fv47 at the handoff, or the reads below are vacuous"
    );

    let (armed, ok) = run_lp(
        "25fv47.mps",
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.before_phase1=true",
        ],
    );
    assert!(ok, "the armed solve must succeed:\n{armed}");
    assert!(armed.contains("Model status: Optimal"), "{armed}");
    assert!(
        stat(&armed, "perturb_before_phase1_applied") > 0,
        "--set lp.simplex.method.dual.perturbation.before_phase1=true must move the guard-only counter:\n{armed}"
    );
    assert_eq!(
        stat(&armed, "perturb_bound_flip_applied"),
        0,
        "the entry perturbation is carried through the handoff, never re-drawn there"
    );

    let (off, ok) = run_lp(
        "25fv47.mps",
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.before_phase1=false",
        ],
    );
    assert!(ok, "the explicit off-switch must be accepted:\n{off}");
    assert_eq!(stat(&off, "perturb_before_phase1_applied"), 0);

    let o = objective(&carry);
    for (name, s) in [("armed", &armed), ("off", &off)] {
        let d = (objective(s) - o).abs();
        assert!(
            d <= 1e-6 * (1.0 + o.abs()),
            "{name}: objective differs from the carry by {d:e}"
        );
    }
}
