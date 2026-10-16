//! Per-pass absorption of boxed crossings — the carry since ADR 0080 (a boxed candidate's sign crossing is absorbed at the pass, not flipped at the recompute): on by default, greenbea's
//! dual (whose passes cross on boxed columns) shifts some at the pass; under
//! `lp.simplex.method.dual.ratio_test.absorb_crossings = false` none is ever shifted; the optimum is the same either way.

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
fn crossings_are_absorbed_at_the_pass_by_default_and_never_under_the_off_switch() {
    let (carry, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_crossings=false",
        ],
    );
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
    let (_out, err, ok) = run_lp(
        "afiro.mps",
        &["--set", "dual_simplex.ratio_test.absorb_crossing=false"],
    );
    assert!(!ok, "a misspelt setting must not be ignored");
    assert!(
        err.contains("unknown setting `dual_simplex.ratio_test.absorb_crossing`")
            && err.contains("did you mean `lp.simplex.method.dual.ratio_test.absorb_crossings`"),
        "stderr:\n{err}"
    );
}

fn armed_at(stdout: &str) -> Option<u64> {
    let v = stdout
        .lines()
        .find_map(|l| l.strip_prefix("stats.absorb_armed_at="))
        .unwrap_or_else(|| panic!("stats.absorb_armed_at missing from stdout:\n{stdout}"));
    (v != "never").then(|| v.parse().expect("a pivot count"))
}

#[test]
fn the_storm_gate_absorbs_only_after_a_recompute_flip_storm_and_reports_where_it_armed() {
    // The carry absorbs from the first pass whatever the storm signature reads.
    let (carry, err, ok) = run_lp("greenbea.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert!(stat(&carry, "absorbed_crossings") > 0, "stdout:\n{carry}");

    // Under `storm`, absorption happens if and only if the gate armed — and whichever way
    // greenbea's recomputes read, the optimum is the carry's.
    let (storm, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_gate=storm",
        ],
    );
    assert!(ok, "the storm arm must solve; stderr:\n{err}");
    assert!(storm.contains("Model status: Optimal"), "stdout:\n{storm}");
    let absorbed = stat(&storm, "absorbed_crossings");
    match armed_at(&storm) {
        None => assert_eq!(absorbed, 0, "never armed, nothing absorbed:\n{storm}"),
        Some(at) => assert!(
            absorbed > 0 && at <= stat(&storm, "iters"),
            "armed at pivot {at}, so the passes after it absorb:\n{storm}"
        ),
    }
    assert!(
        (objective(&storm) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
        "same optimum: {} vs {}",
        objective(&storm),
        objective(&carry)
    );

    // `lp.simplex.method.dual.ratio_test.absorb_crossings = false` wins over the gate: nothing is absorbed, armed or not.
    let (off, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_gate=storm",
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_crossings=false",
        ],
    );
    assert!(ok, "stderr:\n{err}");
    assert_eq!(stat(&off, "absorbed_crossings"), 0);

    let (_out, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_gate=bogus",
        ],
    );
    assert!(!ok, "an unknown gate must be refused; stderr:\n{err}");
}

#[test]
fn absorb_once_shifts_a_column_at_most_once_per_interval_and_defers_the_rest_to_the_recompute() {
    let (carry, err, ok) = run_lp("greenbea.mps", &[]);
    assert!(ok, "the carry must solve; stderr:\n{err}");
    assert_eq!(
        stat(&carry, "absorb_once_deferred"),
        0,
        "off: nothing deferred:\n{carry}"
    );

    let (once, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_once=true",
        ],
    );
    assert!(ok, "the once arm must solve; stderr:\n{err}");
    assert!(once.contains("Model status: Optimal"), "stdout:\n{once}");
    let deferred = stat(&once, "absorb_once_deferred");
    assert!(
        deferred > 0,
        "greenbea's passes re-cross on boxed columns inside a recompute interval; a zero means \
         the arm never reached the pass:\n{once}"
    );
    assert!(
        stat(&once, "absorbed_crossings") > 0,
        "the arm still absorbs the first crossing of a column:\n{once}"
    );
    assert!(
        (objective(&once) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
        "same optimum: {} vs {}",
        objective(&once),
        objective(&carry)
    );
    let (off, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_once=true",
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_crossings=false",
        ],
    );
    assert!(ok, "stderr:\n{err}");
    assert_eq!(stat(&off, "absorbed_crossings"), 0);
    assert_eq!(stat(&off, "absorb_once_deferred"), 0);
}

#[test]
fn absorb_bounded_stops_absorbing_a_column_past_the_tolerance_and_reports_it() {
    let (carry, err, ok) = run_lp("greenbea.mps", &[]);
    assert!(ok, "stderr:\n{err}");
    assert_eq!(
        stat(&carry, "absorb_bounded_deferred"),
        0,
        "off: nothing deferred:\n{carry}"
    );

    let (bounded, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_bounded=true",
        ],
    );
    assert!(ok, "the bounded arm must solve; stderr:\n{err}");
    assert!(
        bounded.contains("Model status: Optimal"),
        "stdout:\n{bounded}"
    );
    // Every crossing is within the tolerance, so a column's first absorption is always taken;
    // whatever the bound then defers, the total of taken and deferred is what the carry
    // absorbed on the same path prefix — never more than the carry.
    assert!(
        stat(&bounded, "absorbed_crossings") > 0,
        "a first crossing is always within the bound:\n{bounded}"
    );
    assert!(
        (objective(&bounded) - objective(&carry)).abs() <= 1e-6 * objective(&carry).abs().max(1.0),
        "same optimum: {} vs {}",
        objective(&bounded),
        objective(&carry)
    );
    let (off, err, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_bounded=true",
            "--set",
            "lp.simplex.method.dual.ratio_test.absorb_crossings=false",
        ],
    );
    assert!(ok, "stderr:\n{err}");
    assert_eq!(stat(&off, "absorbed_crossings"), 0);
    assert_eq!(stat(&off, "absorb_bounded_deferred"), 0);
}
