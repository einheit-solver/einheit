//! The DSE divergence reset is off by default — ADR 0083: the DSE divergence reset is removed: the field's weight schedule. No divergence-triggered exact recompute
//! (HiGHS never recomputes mid-solve); the per-CHUZR exact write and the refactorize sweep stay.
//! Two-arm gate: the shipped default and `lp.simplex.method.dual.pricing.steepest.divergence_max = "off"` report zero divergence
//! recomputes and reach the same optimum as the pre-flip carry (`lp.simplex.method.dual.pricing.steepest.divergence_max = 30`); a
//! malformed value is refused; the numeric form still parses.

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
fn off_disables_the_divergence_recompute_and_keeps_the_optimum() {
    for fixture in ["greenbea.mps", "degen3.mps", "25fv47.mps"] {
        // The pre-flip carry: the bar ADR 0029 (relax the DSE divergence trigger 9 → 30) set.
        let (carry, err, ok) = run_lp(
            fixture,
            &[
                "--set",
                "lp.simplex.method.dual.pricing.steepest.divergence_max=30",
            ],
        );
        assert!(
            ok,
            "{fixture}: the pre-flip carry must solve; stderr:\n{err}"
        );
        // The shipped default is the off arm.
        let (shipped, err, ok) = run_lp(fixture, &[]);
        assert!(ok, "{fixture}: the default must solve; stderr:\n{err}");
        assert_eq!(
            stat(&shipped, "dse_recomputes"),
            0,
            "{fixture}: the shipped default never fires the reset:\n{shipped}"
        );
        let (off, err, ok) = run_lp(
            fixture,
            &[
                "--set",
                "lp.simplex.method.dual.pricing.steepest.divergence_max=off",
            ],
        );
        assert!(ok, "{fixture}: the off arm must solve; stderr:\n{err}");
        assert!(off.contains("Model status: Optimal"), "{fixture}:\n{off}");
        assert_eq!(
            stat(&off, "dse_recomputes"),
            0,
            "{fixture}: no divergence-triggered recompute under `off`:\n{off}"
        );
        assert!(
            (objective(&off) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
            "{fixture}: same optimum: {} vs {}",
            objective(&off),
            objective(&carry)
        );
    }
}

#[test]
fn the_numeric_form_still_parses_and_a_malformed_value_is_refused() {
    let (out, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.pricing.steepest.divergence_max=30",
        ],
    );
    assert!(ok, "the numeric form must parse; stderr:\n{err}");
    assert!(out.contains("Model status: Optimal"));
    let (_out, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.pricing.steepest.divergence_max=bogus",
        ],
    );
    assert!(!ok, "a malformed value must be refused; stderr:\n{err}");
    let (_out, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.pricing.steepest.divergence_max=0.5",
        ],
    );
    assert!(!ok, "a ratio below 1 must be refused; stderr:\n{err}");
}
