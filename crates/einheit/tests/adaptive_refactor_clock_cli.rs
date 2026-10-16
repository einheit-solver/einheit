//! **instance-adaptive refactorize-clock CLI plumbing** — the binary-level complement to the einheit-lp
//! gate (`adaptive_refactor_clock_gate.rs`). The unit gate proves the router routes and preserves
//! the optimum in-process; this test proves the flags reach the **binary** and the routed α
//! surfaces on `stats.adaptive.refactor_clock`:
//!
//!   * `lp.simplex.adaptive.refactor_clock --stats` → the key is present (the α itself, or `0` for
//!     disarmed — which α is the fitted tree's business, not this test's);
//!   * default (no flag) → absent (the router is default-off, so plain einheit is unchanged);
//!   * `--set lp.simplex.adaptive.refactor_clock=true --set lp.simplex.adaptive.refactor_clock=false` → absent (last flag wins, and the
//!     off-switch really switches off);
//!   * `--set lp.simplex.adaptive.refactor_clock=true --set lp.simplex.factorization.refactor_clock=1.5` → absent — an explicit pin on the routed
//!     knob itself always wins over the router (the precedence contract in the CLI docs).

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

fn run_lp(extra: &[&str]) -> String {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let out = Command::new(bin)
        .arg("lp")
        .arg(fixture_path("afiro.mps"))
        .arg("--stats")
        .args(extra)
        .output()
        .expect("einheit lp runs");
    assert!(
        out.status.success(),
        "einheit lp failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("stdout is utf-8")
}

const KEY: &str = "stats.adaptive.refactor_clock=";

#[test]
fn the_flag_surfaces_the_routed_alpha_on_stats() {
    let stdout = run_lp(&["--set", "lp.simplex.adaptive.refactor_clock=true"]);
    let line = stdout
        .lines()
        .find(|l| l.starts_with(KEY))
        .unwrap_or_else(|| panic!("no {KEY} line in:\n{stdout}"));
    let value: f64 = line[KEY.len()..]
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("{line} is not numeric: {e}"));
    assert!(
        value >= 0.0,
        "the routed α is non-negative; 0 encodes the disarmed route"
    );
}

#[test]
fn the_router_is_off_by_default() {
    let stdout = run_lp(&[]);
    assert!(
        !stdout.contains(KEY),
        "plain einheit must run no predictor — found a route in:\n{stdout}"
    );
}

#[test]
fn the_off_switch_switches_it_off() {
    let stdout = run_lp(&[
        "--set",
        "lp.simplex.adaptive.refactor_clock=true",
        "--set",
        "lp.simplex.adaptive.refactor_clock=false",
    ]);
    assert!(!stdout.contains(KEY), "--no- must win as the later flag");
}

#[test]
fn an_explicit_knob_pin_outranks_the_router() {
    // A user who pinned `lp.simplex.factorization.refactor_clock` pinned the knob: the router stands down entirely
    // rather than fighting the pin, and records nothing.
    for pin in [
        ["--set", "lp.simplex.factorization.refactor_clock=1.5"],
        ["--set", "lp.simplex.factorization.refactor_clock=off"],
    ] {
        let stdout = run_lp(&[
            "--set",
            "lp.simplex.adaptive.refactor_clock=true",
            pin[0],
            pin[1],
        ]);
        assert!(
            !stdout.contains(KEY),
            "{pin:?} must outrank --set lp.simplex.adaptive.refactor_clock=true, got:\n{stdout}"
        );
    }
}
